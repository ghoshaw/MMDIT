from __future__ import annotations

import logging
import inspect
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
from mindspeed_mm.fsdp.models.base_model import BaseModel, WeightInitMixin
from mindspeed_mm.fsdp.params.model_args import ModelArguments
from mindspeed_mm.fsdp.utils.dtype import get_dtype
from mindspeed_mm.fsdp.utils.register import model_register

logger = logging.getLogger(__name__)


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(vars(obj))


def _get_arg(config: ModelArguments, name: str, default=None):
    return getattr(config, name, default)


@dataclass
class Wan2_2DiffusersOutput:
    loss: torch.Tensor
    sample: torch.Tensor | None = None


def _apply_rotary_emb(hidden_states: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(hidden_states)


def _attention(query, key, value, attention_mask=None, backend=None):
    try:
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        return dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=backend,
        )
    except Exception:
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        return out.transpose(1, 2)


class WanMindSpeedAttnProcessor:
    _attention_backend = None

    def __init__(self, attn_implementation: Optional[str] = None):
        self.attn_implementation = attn_implementation
        if attn_implementation in ("eager", "sdpa", None):
            self._attention_backend = None
        else:
            self._attention_backend = attn_implementation

    def _get_qkv(self, attn, hidden_states, encoder_hidden_states):
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        if getattr(attn, "fused_projections", False):
            if getattr(attn, "cross_attention_dim_head", None) is None:
                query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            else:
                query = attn.to_q(hidden_states)
                key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(encoder_hidden_states)
            value = attn.to_v(encoder_hidden_states)
        return query, key, value

    def _get_added_kv(self, attn, encoder_hidden_states_img):
        if getattr(attn, "fused_projections", False):
            key_img, value_img = attn.to_added_kv(encoder_hidden_states_img).chunk(2, dim=-1)
        else:
            key_img = attn.add_k_proj(encoder_hidden_states_img)
            value_img = attn.add_v_proj(encoder_hidden_states_img)
        return key_img, value_img

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        is_cross_attention = encoder_hidden_states is not None

        encoder_hidden_states_img = kwargs.get("encoder_hidden_states_image")
        if (
            encoder_hidden_states_img is None
            and encoder_hidden_states is not None
            and getattr(attn, "add_k_proj", None) is not None
        ):
            text_context_length = int(getattr(attn, "text_context_length", 512))
            image_context_length = max(encoder_hidden_states.shape[1] - text_context_length, 0)
            if image_context_length > 0:
                encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
                encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = self._get_qkv(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        ps = get_parallel_state()
        if ps.is_ring_enable():
            raise NotImplementedError(
                "Ring Attention CP for diffusers Wan is not wired in the first wan2_2_diffusers path. "
                "Use ulysses_parallel_size for now or the legacy wan2_2 implementation for Ring CP."
            )
        ulysses_enabled = ps.is_ulysses_enable() and not is_cross_attention
        ulysses_split_sizes = None
        if ulysses_enabled:
            from mindspeed_mm.fsdp.distributed.context_parallel.communication import (
                all_to_all,
                split_forward_gather_backward,
            )
            from mindspeed_mm.fsdp.distributed.context_parallel.utils import cal_split_sizes

            seq_len = query.shape[1]
            ulysses_split_sizes = cal_split_sizes(seq_len, ps.get_ulysses_group_size())
            query = split_forward_gather_backward(query, ps.get_ulysses_group(), dim=1, split_sizes=ulysses_split_sizes)
            key = split_forward_gather_backward(key, ps.get_ulysses_group(), dim=1, split_sizes=ulysses_split_sizes)
            value = split_forward_gather_backward(value, ps.get_ulysses_group(), dim=1, split_sizes=ulysses_split_sizes)
            query = all_to_all(query, ps.get_ulysses_group(), scatter_dim=2, gather_dim=1)
            key = all_to_all(key, ps.get_ulysses_group(), scatter_dim=2, gather_dim=1)
            value = all_to_all(value, ps.get_ulysses_group(), scatter_dim=2, gather_dim=1)

        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = self._get_added_kv(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)
            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))
            hidden_states_img = _attention(query, key_img, value_img, backend=self._attention_backend)
            hidden_states_img = hidden_states_img.flatten(2, 3).type_as(query)

        hidden_states = _attention(query, key, value, attention_mask=attention_mask, backend=self._attention_backend)

        if ulysses_enabled:
            from mindspeed_mm.fsdp.distributed.context_parallel.communication import (
                all_to_all,
                gather_forward_split_backward,
            )

            hidden_states = all_to_all(hidden_states, ps.get_ulysses_group(), scatter_dim=1, gather_dim=2)
            hidden_states = gather_forward_split_backward(
                hidden_states,
                ps.get_ulysses_group(),
                dim=1,
                gather_sizes=ulysses_split_sizes,
            )

        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img
        to_out = getattr(attn, "to_out", None)
        if isinstance(to_out, torch.nn.ModuleList) or isinstance(to_out, torch.nn.Sequential):
            for layer in to_out:
                hidden_states = layer(hidden_states)
        elif to_out is not None:
            hidden_states = to_out(hidden_states)
        else:
            hidden_states = attn.to_out_proj(hidden_states)
        return hidden_states


def apply_wan_transformer_adaptations(model, attn_implementation: Optional[str] = None) -> None:
    patched = 0
    for module in model.modules():
        if hasattr(module, "set_processor") and module.__class__.__name__ == "WanAttention":
            module.set_processor(WanMindSpeedAttnProcessor(attn_implementation=attn_implementation))
            patched += 1
    if patched == 0:
        logger.warning("No diffusers WanAttention modules were patched. Check diffusers version/model layout.")
    else:
        logger.info("Patched %d diffusers Wan attention modules for MindSpeed-MM FSDP2.", patched)


@model_register.register("wan2_2_diffusers")
class Wan2_2DiffusersForTraining(nn.Module, BaseModel, WeightInitMixin):
    def __init__(self, transformer: nn.Module, config: ModelArguments | None = None):
        super().__init__()
        self.transformer = transformer
        self.model_args = config
        self.loss_reduction = _get_arg(config, "loss_reduction", "mean") if config is not None else "mean"

    def float(self):
        return self

    @classmethod
    def _build_transformer_from_config(cls, config: ModelArguments):
        try:
            from diffusers import WanTransformer3DModel
        except ImportError as exc:
            raise ImportError("wan2_2_diffusers requires diffusers with WanTransformer3DModel.") from exc

        transformer_kwargs = _as_dict(_get_arg(config, "transformer", {}))
        if not transformer_kwargs and config.model_name_or_path:
            transformer_subfolder = _get_arg(config, "transformer_subfolder", "transformer")
            try:
                transformer_config = WanTransformer3DModel.load_config(
                    config.model_name_or_path,
                    subfolder=transformer_subfolder,
                    local_files_only=True,
                )
                return WanTransformer3DModel.from_config(transformer_config)
            except Exception as exc:
                raise ValueError(
                    "`wan2_2_diffusers` meta initialization requires either `model.transformer` kwargs "
                    "or a local diffusers transformer config under `model.model_name_or_path`."
                ) from exc
        return WanTransformer3DModel(**transformer_kwargs)

    @classmethod
    def _from_config(cls, config: ModelArguments) -> "Wan2_2DiffusersForTraining":
        transformer = cls._build_transformer_from_config(config)
        apply_wan_transformer_adaptations(transformer, attn_implementation=config.attn_implementation)
        return cls(transformer=transformer, config=config)

    @classmethod
    def from_pretrained(cls, config: ModelArguments) -> "Wan2_2DiffusersForTraining":
        try:
            from diffusers import WanTransformer3DModel
        except ImportError as exc:
            raise ImportError("wan2_2_diffusers requires diffusers with WanTransformer3DModel.") from exc

        transformer_subfolder = _get_arg(config, "transformer_subfolder", "transformer")
        dtype = get_dtype(_get_arg(config, "dtype", "fp32"))
        transformer = WanTransformer3DModel.from_pretrained(
            config.model_name_or_path,
            subfolder=transformer_subfolder,
            torch_dtype=dtype,
            local_files_only=True,
        )
        apply_wan_transformer_adaptations(transformer, attn_implementation=config.attn_implementation)
        return cls(transformer=transformer, config=config)

    @staticmethod
    def _first(batch: dict[str, Any], *keys: str):
        for key in keys:
            value = batch.get(key)
            if value is not None:
                return value
        return None

    @staticmethod
    def _stack_if_needed(value: Any, name: str):
        if isinstance(value, list):
            if not value:
                return value
            if all(isinstance(item, torch.Tensor) for item in value):
                return torch.stack(value, dim=0)
            raise TypeError(f"`{name}` must be a tensor or a list of tensors, got list with mixed values.")
        return value

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        diff = (pred.float() - target.float()).pow(2)
        if mask is not None:
            mask = mask.to(device=diff.device, dtype=diff.dtype)
            while mask.ndim < diff.ndim:
                mask = mask.unsqueeze(-1)
            denom = mask.mean().clamp_min(1e-6)
            diff = diff * mask / denom
        if self.loss_reduction == "sum":
            return diff.sum()
        return diff.mean()

    def _call_transformer(
        self,
        hidden_states: torch.Tensor,
        timesteps: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
        encoder_attention_mask: torch.Tensor | None,
    ):
        forward_signature = inspect.signature(self.transformer.forward)
        kwargs = {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "return_dict": True,
        }
        if "timestep" in forward_signature.parameters:
            kwargs["timestep"] = timesteps
        else:
            kwargs["timestep_seq"] = timesteps
        if encoder_hidden_states_image is not None:
            kwargs["encoder_hidden_states_image"] = encoder_hidden_states_image
        if encoder_attention_mask is not None and "encoder_attention_mask" in forward_signature.parameters:
            kwargs["encoder_attention_mask"] = encoder_attention_mask
        return self.transformer(**kwargs)

    def forward(self, use_cache: bool = False, **batch: Any) -> Wan2_2DiffusersOutput:
        _ = use_cache
        hidden_states = self._first(batch, "hidden_states", "noisy_latents")
        if hidden_states is None:
            raise ValueError(
                "Wan2.2 DiT transformer requires prepared `hidden_states` or `noisy_latents`. "
                "Noise sampling and target construction should be handled by wan_condition."
            )
        hidden_states = self._stack_if_needed(hidden_states, "hidden_states")

        encoder_hidden_states = self._first(batch, "encoder_hidden_states", "prompt_embeds", "prompt")
        if encoder_hidden_states is None:
            raise ValueError("Wan2.2 DiT training requires `encoder_hidden_states` or `prompt_embeds`.")
        encoder_hidden_states = self._stack_if_needed(encoder_hidden_states, "encoder_hidden_states")
        if not isinstance(encoder_hidden_states, torch.Tensor):
            raise TypeError(
                "`encoder_hidden_states` must be tensor embeddings. Raw text prompts should be encoded by "
                "DiTConditioningManager before Wan2.2 forward."
            )

        timesteps = self._first(batch, "timestep", "timesteps", "video_timesteps")
        target = self._first(batch, "training_target", "target", "video_target_velocity")
        if target is None:
            raise ValueError("Wan2.2 DiT transformer requires `training_target` prepared by wan_condition.")
        if timesteps is None:
            raise ValueError("Wan2.2 DiT transformer requires `timestep` or `timesteps` prepared by wan_condition.")

        hidden_states = hidden_states.contiguous()
        target = self._stack_if_needed(target, "training_target")
        if isinstance(timesteps, list):
            timesteps = torch.as_tensor(timesteps, device=hidden_states.device, dtype=hidden_states.dtype)
        else:
            timesteps = timesteps.to(device=hidden_states.device, dtype=hidden_states.dtype)
        target = target.to(device=hidden_states.device, dtype=hidden_states.dtype)

        encoder_hidden_states_image = self._first(batch, "encoder_hidden_states_image", "image_embeds", "i2v_clip_feature")
        encoder_hidden_states_image = self._stack_if_needed(encoder_hidden_states_image, "encoder_hidden_states_image")
        encoder_attention_mask = self._first(batch, "encoder_attention_mask", "prompt_attention_mask", "attention_mask")
        if isinstance(encoder_attention_mask, list):
            encoder_attention_mask = torch.as_tensor(encoder_attention_mask, device=hidden_states.device)
        elif encoder_attention_mask is not None:
            encoder_attention_mask = encoder_attention_mask.to(device=hidden_states.device, non_blocking=True)
        transformer_output = self._call_transformer(
            hidden_states=hidden_states,
            timesteps=timesteps,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_image=encoder_hidden_states_image,
            encoder_attention_mask=encoder_attention_mask,
        )
        pred = getattr(transformer_output, "sample", transformer_output)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]

        loss = self._compute_loss(pred, target, batch.get("loss_mask"))
        return Wan2_2DiffusersOutput(loss=loss.float(), sample=pred)

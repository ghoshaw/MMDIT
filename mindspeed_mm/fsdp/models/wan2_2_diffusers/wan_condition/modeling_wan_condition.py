from __future__ import annotations

from typing import Any

import torch
from torch import nn

from mindspeed_mm.fsdp.tasks.dit.arguments import DiTConditionModelArguments, DiTTaskArguments
from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
from mindspeed_mm.fsdp.utils.device import get_device_type
from mindspeed_mm.fsdp.utils.dtype import get_dtype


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


def _freeze_module(module: nn.Module) -> None:
    module.requires_grad_(False)
    module.eval()


def _load_video_tensor_from_path(path: str) -> torch.Tensor:
    try:
        from decord import VideoReader, cpu
    except ImportError as exc:
        raise ImportError("Loading video from path requires decord.") from exc

    vr = VideoReader(str(path), ctx=cpu(0))
    frames = vr.get_batch(list(range(len(vr)))).asnumpy()
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


def _stack_tensor_list(value: list[Any], name: str) -> torch.Tensor:
    if not value or not all(isinstance(item, torch.Tensor) for item in value):
        raise TypeError(f"`{name}` must be a tensor or a non-empty list of tensors.")
    first_shape = value[0].shape
    if not all(item.shape == first_shape for item in value):
        raise ValueError(
            f"`{name}` contains variable-shape tensors. Pad or bucket videos before online VAE encoding."
        )
    return torch.stack(value, dim=0)


def _broadcast_tensor_from_group_owner(tensor: torch.Tensor, group_name: str | None) -> torch.Tensor:
    if not group_name or not torch.distributed.is_initialized():
        return tensor

    from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state

    group = get_parallel_state().get_group(group_name)
    src_global_rank = torch.distributed.get_global_rank(group, 0)
    torch.distributed.broadcast(tensor, src=src_global_rank, group=group)
    return tensor


def _broadcast_outputs_from_group_owner(outputs: dict[str, Any], group_name: str | None) -> dict[str, Any]:
    if not group_name:
        return outputs
    return {
        key: _broadcast_tensor_from_group_owner(value, group_name) if isinstance(value, torch.Tensor) else value
        for key, value in outputs.items()
    }


def _first(batch: dict[str, Any], *keys: str):
    for key in keys:
        value = batch.get(key)
        if value is not None:
            return value
    return None


def _stack_if_needed(value: Any, name: str):
    if isinstance(value, list):
        if not value:
            return value
        if all(isinstance(item, torch.Tensor) for item in value):
            return torch.stack(value, dim=0)
        raise TypeError(f"`{name}` must be a tensor or a list of tensors, got list with mixed values.")
    return value


def _make_generator(device: str) -> torch.Generator:
    try:
        return torch.Generator(device=device)
    except RuntimeError:
        return torch.Generator(device="cpu")


class TextConditionEncoder(nn.Module):
    TRANSFORMERS_MAPPING = {
        "umt5": "UMT5EncoderModel",
        "mt5": "MT5EncoderModel",
        "t5": "T5EncoderModel",
    }

    def __init__(self, spec: DiTConditionModelArguments):
        super().__init__()
        self.spec = spec
        self.tokenizer = None
        self.model = None

        if spec.model_name_or_path is None:
            raise ValueError(f"Condition model `{spec.name}` requires `model_name_or_path`.")

        import transformers

        tokenizer_path = spec.tokenizer_name_or_path or spec.model_name_or_path
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=spec.trust_remote_code,
            local_files_only=True,
        )

        model_cls_name = self.TRANSFORMERS_MAPPING.get(spec.type)
        if model_cls_name is None:
            raise ValueError(f"Unsupported text condition model type: {spec.type}")
        model_cls = getattr(transformers, model_cls_name)
        dtype = get_dtype(spec.dtype)
        self.model = model_cls.from_pretrained(
            spec.model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=spec.trust_remote_code,
            local_files_only=True,
        )

        if not spec.trainable:
            _freeze_module(self.model)

    @property
    def trainable(self) -> bool:
        return bool(self.spec.trainable)

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        if self.spec.hidden_states_key in batch:
            return {}

        prompt = batch.get(self.spec.input_key)
        input_ids = batch.get(f"{self.spec.name}_input_ids")
        if input_ids is None:
            input_ids = batch.get("input_ids")
        attention_mask = batch.get(f"{self.spec.name}_attention_mask")
        if attention_mask is None:
            attention_mask = batch.get("attention_mask")

        if prompt is None and input_ids is None:
            return {}

        device = torch.device(get_device_type())
        if input_ids is None:
            prompts = prompt if isinstance(prompt, list) else [prompt]
            encoded = self.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=self.spec.max_sequence_length,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")

        if isinstance(input_ids, list):
            input_ids = torch.as_tensor(input_ids)
        if isinstance(attention_mask, list):
            attention_mask = torch.as_tensor(attention_mask)

        input_ids = input_ids.to(device=device, non_blocking=True)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=device, non_blocking=True)

        context = torch.enable_grad() if self.trainable else torch.no_grad()
        with context:
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=self.spec.output_key == "hidden_states",
            )
            hidden_states = getattr(output, self.spec.output_key)
            if self.spec.output_key == "hidden_states":
                hidden_states = hidden_states[-1]

        return {
            self.spec.hidden_states_key: hidden_states,
            self.spec.attention_mask_key: attention_mask,
        }


class WanVAEEncoder(nn.Module):
    def __init__(self, dit_args: DiTTaskArguments):
        super().__init__()
        self.config = dit_args.vae
        self.vae = None
        self.enabled = dit_args.training_task != "offline_training" and self.config.mode != "offline"

        if not self.enabled:
            return
        if self.config.model_name_or_path is None:
            raise ValueError("`dit.vae.model_name_or_path` is required when VAE mode is online.")

        from diffusers import AutoencoderKLWan

        dtype = get_dtype(self.config.dtype)
        self.vae = AutoencoderKLWan.from_pretrained(
            self.config.model_name_or_path,
            subfolder=self.config.subfolder,
            torch_dtype=dtype,
            local_files_only=True,
        )
        if self.config.mode == "online_frozen" or not self.config.trainable:
            _freeze_module(self.vae)

    @property
    def trainable(self) -> bool:
        return (
            self.enabled
            and self.vae is not None
            and self.config.mode == "online_trainable"
            and bool(self.config.trainable)
        )

    def _normalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        vae_config = getattr(self.vae, "config", None)
        if not self.config.normalize_latents or vae_config is None:
            return latents

        mean = getattr(vae_config, "latents_mean", None)
        std = getattr(vae_config, "latents_std", None)
        if mean is None or std is None:
            return latents

        mean_t = torch.tensor(mean, device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1, 1)
        std_t = torch.tensor(std, device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1, 1)
        return (latents - mean_t) / std_t

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            return {}
        if self.config.latents_key in batch:
            return {}
        if self.config.mode == "offline":
            raise ValueError(f"`dit.vae.mode=offline` requires dataset batch key `{self.config.latents_key}`.")

        video = batch.get(self.config.input_key)
        if video is None:
            video_path = batch.get(f"{self.config.input_key}_path")
            if video_path is not None:
                if isinstance(video_path, list):
                    video = [_load_video_tensor_from_path(str(path)) for path in video_path]
                    video = torch.stack(video, dim=0)
                else:
                    video = _load_video_tensor_from_path(str(video_path))
        if video is None:
            return {}

        device = torch.device(get_device_type())
        self.vae.to(device)
        if isinstance(video, list):
            video = _stack_tensor_list(video, self.config.input_key)
        if video.ndim == 4:
            video = video.unsqueeze(0)
        video = video.to(device=device, dtype=next(self.vae.parameters()).dtype, non_blocking=True)
        if video.ndim == 5 and video.shape[2] in (1, 3, 4):
            video = video.permute(0, 2, 1, 3, 4).contiguous()
        if video.dtype.is_floating_point and video.max() > 2:
            video = video / 127.5 - 1.0

        context = torch.enable_grad() if self.trainable else torch.no_grad()
        with context:
            posterior = self.vae.encode(video).latent_dist
            if self.config.sample:
                latents = posterior.sample()
            else:
                latents = posterior.mode() if hasattr(posterior, "mode") else posterior.mean
            latents = self._normalize_latents(latents)

        return {self.config.latents_key: latents}


class WanDiTPipelineCondition(nn.Module):
    def __init__(self, dit_args: DiTTaskArguments):
        super().__init__()
        self.dit_args = dit_args
        self.scheduler = None
        self.timesteps_ready = False
        self.loss_target = dit_args.loss_target
        self.num_train_timesteps = 1000
        self.generator = _make_generator(get_device_type())
        if torch.distributed.is_initialized() and hasattr(get_parallel_state(), "get_dp_rank"):
            dp_rank = get_parallel_state().get_dp_rank()
        else:
            dp_rank = 0
        self.generator.manual_seed(int(getattr(dit_args, "seed", 42)) + dp_rank)

        try:
            from diffusers import FlowMatchEulerDiscreteScheduler
        except ImportError:
            FlowMatchEulerDiscreteScheduler = None

        vae_path = dit_args.vae.model_name_or_path
        if FlowMatchEulerDiscreteScheduler is not None and vae_path:
            try:
                self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                    vae_path,
                    subfolder="scheduler",
                    local_files_only=True,
                )
            except Exception:
                self.scheduler = None
        if self.scheduler is None and FlowMatchEulerDiscreteScheduler is not None:
            self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=self.num_train_timesteps)

    def _sample_timesteps(self, latents: torch.Tensor) -> torch.Tensor:
        device = latents.device
        if self.scheduler is not None and hasattr(self.scheduler, "timesteps"):
            if not self.timesteps_ready:
                self.scheduler.set_timesteps(self.num_train_timesteps, device=device)
                self.timesteps_ready = True
            indices = torch.randint(
                0,
                len(self.scheduler.timesteps),
                (latents.shape[0],),
                device=device,
                generator=self.generator if self.generator.device == device else None,
            )
            return self.scheduler.timesteps[indices].to(device=device, dtype=latents.dtype)
        return torch.randint(
            0,
            self.num_train_timesteps,
            (latents.shape[0],),
            device=device,
            generator=self.generator if self.generator.device == device else None,
        ).to(latents.dtype)

    def _add_noise(self, latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if self.scheduler is not None and hasattr(self.scheduler, "scale_noise"):
            return self.scheduler.scale_noise(latents, timesteps, noise)

        sigma = timesteps.float() / float(max(self.num_train_timesteps - 1, 1))
        while sigma.ndim < latents.ndim:
            sigma = sigma.view(*sigma.shape, 1)
        sigma = sigma.to(device=latents.device, dtype=latents.dtype)
        return (1.0 - sigma) * latents + sigma * noise

    def _target(self, latents: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        if self.loss_target in ("epsilon", "noise"):
            return noise
        return noise - latents

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        if _first(batch, "hidden_states", "noisy_latents") is not None and _first(
            batch, "training_target", "target", "video_target_velocity"
        ) is not None:
            return {}

        latents = _first(batch, "latents", "video_latent")
        if latents is None:
            return {}
        latents = _stack_if_needed(latents, "latents")
        if not isinstance(latents, torch.Tensor):
            raise TypeError("Wan condition pipeline requires tensor `latents` before DiT forward.")

        noise = _stack_if_needed(batch.get("noise"), "noise")
        timesteps = _first(batch, "timestep", "timesteps", "video_timesteps")
        target = _first(batch, "training_target", "target", "video_target_velocity")

        latents = latents.contiguous()
        if noise is None:
            noise = torch.randn(
                latents.shape,
                device=latents.device,
                dtype=latents.dtype,
                generator=self.generator if self.generator.device == latents.device else None,
            )
        else:
            noise = noise.to(device=latents.device, dtype=latents.dtype)
        if timesteps is None:
            timesteps = self._sample_timesteps(latents)
        elif isinstance(timesteps, list):
            timesteps = torch.as_tensor(timesteps, device=latents.device, dtype=latents.dtype)
        else:
            timesteps = timesteps.to(device=latents.device, dtype=latents.dtype)
        if target is None:
            target = self._target(latents, noise)
        else:
            target = _stack_if_needed(target, "training_target").to(device=latents.device, dtype=latents.dtype)

        return {
            "hidden_states": self._add_noise(latents, noise, timesteps),
            "timestep": timesteps,
            "training_target": target,
            "latents": latents,
        }


class DiTConditioningManager(nn.Module):
    def __init__(self, dit_args: DiTTaskArguments):
        super().__init__()
        self.dit_args = dit_args
        self.condition_models = nn.ModuleDict()
        self.enable_condition_encoding = dit_args.training_task in ("online_training", "offline_embedding")
        if self.enable_condition_encoding:
            for raw_spec in dit_args.condition_models:
                spec = self.normalize_condition_spec(raw_spec)
                if spec.type == "custom":
                    raise NotImplementedError("Custom condition models should be provided by a task-specific plugin.")
                self.condition_models[spec.name] = TextConditionEncoder(spec)
        self.vae = WanVAEEncoder(dit_args)
        self.pipeline = WanDiTPipelineCondition(dit_args)

    @staticmethod
    def normalize_condition_spec(raw_spec: Any) -> DiTConditionModelArguments:
        if isinstance(raw_spec, DiTConditionModelArguments):
            return raw_spec
        return DiTConditionModelArguments(**_as_dict(raw_spec))

    def frozen_module_names(self) -> list[str]:
        names = []
        for name, module in self.condition_models.items():
            if isinstance(module, TextConditionEncoder) and not module.trainable:
                names.append(f"conditioning.condition_models.{name}")
        if self.vae.vae is not None and not self.vae.trainable:
            names.append("conditioning.vae")
        return names

    def trainable_module_names(self) -> list[str]:
        names = []
        for name, module in self.condition_models.items():
            if isinstance(module, TextConditionEncoder) and module.trainable:
                names.append(f"conditioning.condition_models.{name}")
        if self.vae.vae is not None and self.vae.trainable:
            names.append("conditioning.vae")
        return names

    def named_fsdp_module_specs(self) -> list[tuple[str, str]]:
        specs = []
        for name, module in self.condition_models.items():
            if isinstance(module, TextConditionEncoder) and module.trainable and module.spec.fsdp_group:
                specs.append((f"conditioning.condition_models.{name}", module.spec.fsdp_group))
        if self.vae.vae is not None and self.vae.trainable and self.dit_args.vae.fsdp_group:
            specs.append(("conditioning.vae", self.dit_args.vae.fsdp_group))
        return specs

    def prepare_batch(self, batch: dict[str, Any], require_latents: bool = True) -> dict[str, Any]:
        prepared = dict(batch)
        for model in self.condition_models.values():
            outputs = model(prepared)
            group_name = getattr(model.spec, "fsdp_group", None)
            prepared.update(_broadcast_outputs_from_group_owner(outputs, group_name))
        if require_latents:
            outputs = self.vae(prepared)
            prepared.update(_broadcast_outputs_from_group_owner(outputs, self.dit_args.vae.fsdp_group))
        prepared.update(self.pipeline(prepared))
        return prepared

    def prepare_offline_embedding_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        prepared = dict(batch)
        if self.enable_condition_encoding:
            for model in self.condition_models.values():
                outputs = model(prepared)
                group_name = getattr(model.spec, "fsdp_group", None)
                prepared.update(_broadcast_outputs_from_group_owner(outputs, group_name))
        if self.vae.enabled:
            outputs = self.vae(prepared)
            prepared.update(_broadcast_outputs_from_group_owner(outputs, self.dit_args.vae.fsdp_group))
        prepared.update(self.pipeline(prepared))
        return prepared


__all__ = [
    "DiTConditioningManager",
    "TextConditionEncoder",
    "WanDiTPipelineCondition",
    "WanVAEEncoder",
]

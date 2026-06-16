from __future__ import annotations

from importlib import import_module
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import torch
from torch import nn

from mindspeed_mm.fsdp.tasks.dit.arguments import DiTConditionModelArguments, DiTTaskArguments

if TYPE_CHECKING:
    from mindspeed_mm.fsdp.models.wan2_2_diffusers.wan_condition import DiTConditioningManager as _WanConditioningManager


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


def _load_default_conditioning_manager_cls():
    module = import_module("mindspeed_mm.fsdp.models.wan2_2_diffusers.wan_condition")
    return module.DiTConditioningManager


class DiTConditioningManager(nn.Module):
    @staticmethod
    def normalize_condition_spec(raw_spec: Any) -> DiTConditionModelArguments:
        if isinstance(raw_spec, DiTConditionModelArguments):
            return raw_spec
        return DiTConditionModelArguments(**_as_dict(raw_spec))

    def __new__(cls, dit_args: DiTTaskArguments):
        manager_cls = _load_default_conditioning_manager_cls()
        return manager_cls(dit_args)


@dataclass
class DiTModelOutput:
    loss: torch.Tensor


class DiTTrainingModel(nn.Module):
    def __init__(
        self,
        dit_model: nn.Module | None,
        conditioning: "DiTConditioningManager | _WanConditioningManager",
        dit_args: DiTTaskArguments,
    ):
        super().__init__()
        self.dit_model = dit_model
        self.conditioning = conditioning
        self.dit_args = dit_args

    def prepare_condition_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        return self.conditioning.prepare_offline_embedding_batch(batch)

    def forward(self, **batch: Any):
        if self.dit_model is None:
            raise RuntimeError("DiT model is not built for offline embedding.")

        if self.dit_args.training_task in ("online_training", "offline_training"):
            batch = self.conditioning.prepare_batch(
                batch,
                require_latents=self.dit_args.training_task == "online_training",
            )

        return self.dit_model(**batch)


__all__ = [
    "DiTConditioningManager",
    "DiTModelOutput",
    "DiTTrainingModel",
]

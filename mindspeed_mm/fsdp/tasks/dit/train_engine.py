from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from mindspeed.fsdp.utils.log import print_rank
from mindspeed_mm.fsdp.data.data_utils.utils import build_iterations
from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
from mindspeed_mm.fsdp.train.train_engine import TrainEngine
from mindspeed_mm.fsdp.utils.dtype import get_dtype
from mindspeed_mm.fsdp.utils.device import get_device_type

logger = logging.getLogger(__name__)


def move_nested_to_device(obj: Any, float_dtype=None, non_blocking: bool = False) -> Any:
    if isinstance(obj, torch.Tensor):
        dtype = float_dtype if torch.is_floating_point(obj) else None
        return obj.to(device=get_device_type(), dtype=dtype, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: move_nested_to_device(v, float_dtype=float_dtype, non_blocking=non_blocking) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_nested_to_device(v, float_dtype=float_dtype, non_blocking=non_blocking) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_nested_to_device(v, float_dtype=float_dtype, non_blocking=non_blocking) for v in obj)
    return obj


class DiTTrainEngine(TrainEngine):
    def get_batch(self, data_iterator):
        if data_iterator is None:
            raise ValueError("Data iterator is None. Unable to retrieve batch.")
        batch = next(data_iterator)
        if not self.args.data or not self.args.data.dataloader_param.enable_preload:
            param_dtype = self.args.parallel.fsdp_plan.param_dtype
            batch = move_nested_to_device(batch, get_dtype(param_dtype) if param_dtype else None)
        return batch


class OfflineEmbeddingSaver:
    def __init__(self, save_dir: str, max_items_per_shard: int = 1000):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.max_items_per_shard = max(1, int(max_items_per_shard))
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.buffer: list[dict[str, Any]] = []
        self.shard_idx = 0

    @staticmethod
    def _cpu_recursive(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu()
        if isinstance(obj, dict):
            return {k: OfflineEmbeddingSaver._cpu_recursive(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [OfflineEmbeddingSaver._cpu_recursive(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(OfflineEmbeddingSaver._cpu_recursive(v) for v in obj)
        return obj

    def append(self, item: dict[str, Any]) -> None:
        self.buffer.append(self._cpu_recursive(item))
        if len(self.buffer) >= self.max_items_per_shard:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        path = self.save_dir / f"rank_{self.rank:05d}_shard_{self.shard_idx:05d}.pt"
        torch.save(self.buffer, path)
        print_rank(logger.info, f"Saved offline DiT embeddings to {path}")
        self.buffer = []
        self.shard_idx += 1


def _unbatch_dict(batch: dict[str, Any]) -> list[dict[str, Any]]:
    tensor_lengths = [v.shape[0] for v in batch.values() if isinstance(v, torch.Tensor) and v.ndim > 0]
    list_lengths = [len(v) for v in batch.values() if isinstance(v, list)]
    lengths = tensor_lengths or list_lengths
    if not lengths:
        return [batch]
    batch_size = lengths[0]
    items = []
    for idx in range(batch_size):
        item = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
                item[key] = value[idx]
            elif isinstance(value, list) and len(value) == batch_size:
                item[key] = value[idx]
            else:
                item[key] = value
        items.append(item)
    return items


def _filter_embedding_item(item: dict[str, Any], keep_keys: list[str]) -> dict[str, Any]:
    if not keep_keys:
        return item
    return {key: value for key, value in item.items() if key in keep_keys}


class DiTOfflineEmbeddingEngine:
    def __init__(self, args, train_dataloader, model, save_dir: str, max_items_per_shard: int):
        self.args = args
        self.train_dataloader = train_dataloader
        self.model = model
        self.saver = OfflineEmbeddingSaver(save_dir, max_items_per_shard=max_items_per_shard)

    @torch.no_grad()
    def train(self):
        param_dtype = get_dtype(self.args.parallel.fsdp_plan.param_dtype) if self.args.parallel.fsdp_plan.param_dtype else None
        iterator = iter(self.train_dataloader)
        max_steps = self.args.training.train_iters if self.args.training.train_iters > 0 else None
        step = 0
        self.model.eval()
        while max_steps is None or step < max_steps:
            try:
                batch = next(iterator)
            except StopIteration:
                break
            batch = move_nested_to_device(batch, float_dtype=param_dtype)
            prepared = self.model.prepare_condition_batch(batch)
            for item in _unbatch_dict(prepared):
                keep_keys = list(getattr(self.args.dit, "offline_embedding_keep_keys", []) or [])
                self.saver.append(_filter_embedding_item(item, keep_keys))
            step += 1
        self.saver.flush()
        if torch.distributed.is_initialized():
            torch.distributed.barrier(group=get_parallel_state().get_dp_group())

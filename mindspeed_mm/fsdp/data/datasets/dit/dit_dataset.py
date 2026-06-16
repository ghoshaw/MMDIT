from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from mindspeed_mm.fsdp.utils.register import data_register

logger = logging.getLogger(__name__)


@dataclass
class DiTDatasetArgs:
    dataset_dir: str = "."
    dataset: str | None = None
    max_samples: int | None = None
    prompt_key: str = "prompt"
    video_key: str = "video"
    audio_key: str = "audio"
    path_key: str = "path"
    load_video: bool = False
    video_root: str | None = None
    recursive: bool = True
    latents_dir: str = "latents"
    conditions_dir: str = "conditions"
    audio_latents_dir: str = "audio_latents"
    with_audio: bool = False
    condition_key_map: dict[str, str] = field(default_factory=dict)


def _to_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(vars(obj))


def _resolve_args(basic_param: Any, dataset_param: Any) -> DiTDatasetArgs:
    merged: dict[str, Any] = {}
    dataset_param_dict = _to_dict(dataset_param)
    custom = dataset_param_dict.get("dit_dataset_custom", {})
    if isinstance(custom, dict):
        merged.update(custom)
    merged.update(_to_dict(basic_param))
    valid = {f.name for f in fields(DiTDatasetArgs)}
    return DiTDatasetArgs(**{k: v for k, v in merged.items() if k in valid})


def _load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("data", "samples", "records"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list or dict with list records: {path}")
    return [x if isinstance(x, dict) else {"value": x} for x in data]


def _read_dataset_list(args: DiTDatasetArgs) -> list[dict[str, Any]]:
    root = Path(args.dataset_dir).expanduser()
    dataset = args.dataset
    if dataset is None:
        for candidate in ("data.json", "dataset.json"):
            if (root / candidate).is_file():
                dataset = candidate
                break
    if dataset is None:
        raise ValueError("`dataset` or a data.json/dataset.json file must be provided for dit_raw.")

    dataset_path = Path(dataset).expanduser()
    if not dataset_path.is_absolute():
        dataset_path = root / dataset_path
    if dataset_path.suffix.lower() == ".json":
        return _load_json_records(dataset_path)

    records: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "," in line:
                data_root, json_file = [part.strip() for part in line.split(",", 1)]
                sub_root = Path(data_root).expanduser()
                sub_path = Path(json_file).expanduser()
                if not sub_path.is_absolute():
                    sub_path = sub_root / sub_path
                for record in _load_json_records(sub_path):
                    record.setdefault("_dataset_root", str(sub_root))
                    records.append(record)
            else:
                path = Path(line).expanduser()
                if not path.is_absolute():
                    path = root / path
                records.extend(_load_json_records(path))
    return records


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, sub_value in value.items():
            next_prefix = f"{prefix}_{key}" if prefix else str(key)
            _flatten(next_prefix, sub_value, out)
    else:
        out[prefix] = value


def _flatten_item(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in item.items():
        _flatten(str(key), value, out)
    return out


def _pick_prompt(record: dict[str, Any], args: DiTDatasetArgs) -> str:
    for key in (args.prompt_key, "cap", "caption", "text", "prompt", "input"):
        value = record.get(key)
        if value is not None:
            return str(value)
    return ""


def _resolve_media_path(record: dict[str, Any], args: DiTDatasetArgs) -> str | None:
    for key in (args.video_key, args.path_key, "video_path", "media_path", "path"):
        value = record.get(key)
        if value is not None:
            path = Path(str(value)).expanduser()
            if not path.is_absolute():
                root = Path(record.get("_dataset_root") or args.video_root or args.dataset_dir).expanduser()
                path = root / path
            return str(path)
    return None


def _maybe_load_pt_value(value: Any, root: Path) -> Any:
    if isinstance(value, dict):
        return {key: _maybe_load_pt_value(sub_value, root) for key, sub_value in value.items()}
    if isinstance(value, list):
        return [_maybe_load_pt_value(item, root) for item in value]
    if not isinstance(value, str):
        return value

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    if path.suffix.lower() == ".pt" and path.is_file():
        return torch.load(path, map_location="cpu", weights_only=False)
    return value


def _load_video_tensor(path: str) -> torch.Tensor:
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(path, ctx=cpu(0))
        frames = vr.get_batch(list(range(len(vr)))).asnumpy()
        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
        return tensor
    except ImportError as exc:
        raise ImportError("`dit_raw.load_video=true` requires decord to load video files.") from exc


def _collate_values(values: list[Any]) -> Any:
    first = values[0]
    if isinstance(first, torch.Tensor) and all(isinstance(v, torch.Tensor) and v.shape == first.shape for v in values):
        return torch.stack(values, dim=0)
    if isinstance(first, dict):
        keys = set().union(*(v.keys() for v in values if isinstance(v, dict)))
        return {key: _collate_values([v.get(key) for v in values]) for key in keys}
    return values


def dit_collate_fn(features: list[dict[str, Any]]) -> dict[str, Any]:
    if not features:
        return {}
    keys = set().union(*(feature.keys() for feature in features))
    return {key: _collate_values([feature.get(key) for feature in features]) for key in keys}


@data_register.register("dit_raw")
class DiTRawDataset(Dataset):
    def __init__(self, basic_param, preprocess_param=None, dataset_param=None, **kwargs):
        _ = (preprocess_param, kwargs)
        self.args = _resolve_args(basic_param, dataset_param)
        records = _read_dataset_list(self.args)
        if self.args.max_samples is not None:
            records = records[: self.args.max_samples]
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = dict(self.records[index])
        item: dict[str, Any] = {
            "prompt": _pick_prompt(record, self.args),
            "sample_index": index,
        }
        video_path = _resolve_media_path(record, self.args)
        media_path_keys = {self.args.video_key, self.args.path_key, "video_path", "media_path", "path"}
        if video_path is not None:
            if self.args.load_video:
                item["video"] = _load_video_tensor(video_path)
            else:
                item["video_path"] = video_path
        if self.args.audio_key in record:
            item["audio"] = record[self.args.audio_key]
        for key, value in record.items():
            if key not in item and key not in {"_dataset_root"} and key not in media_path_keys:
                item.setdefault(key, value)
        return _flatten_item(item)

    def collate_fn(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        return dit_collate_fn(features)


@data_register.register("dit_precomputed")
class DiTPrecomputedDataset(Dataset):
    def __init__(self, basic_param, preprocess_param=None, dataset_param=None, **kwargs):
        _ = (preprocess_param, kwargs)
        self.args = _resolve_args(basic_param, dataset_param)
        self.root = Path(self.args.dataset_dir).expanduser().resolve()
        self.samples = self._build_index()
        if self.args.max_samples is not None:
            self.samples = self.samples[: self.args.max_samples]
        self._cache_path: Path | None = None
        self._cache_obj: Any = None

    def _glob_pt(self, path: Path) -> list[Path]:
        if not path.exists():
            return []
        pattern = "**/*.pt" if self.args.recursive else "*.pt"
        return sorted(path.glob(pattern))

    def _build_index(self) -> list[Any]:
        dataset = self.args.dataset
        if dataset:
            dataset_path = Path(dataset).expanduser()
            if not dataset_path.is_absolute():
                dataset_path = self.root / dataset_path
            if dataset_path.suffix.lower() == ".json":
                return _load_json_records(dataset_path)

        shard_files = self._glob_pt(self.root)
        if shard_files:
            samples: list[Any] = []
            for path in shard_files:
                rel_parts = set(path.relative_to(self.root).parts[:-1])
                if rel_parts & {self.args.latents_dir, self.args.conditions_dir, self.args.audio_latents_dir}:
                    continue
                loaded = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(loaded, list):
                    samples.extend((path, i) for i in range(len(loaded)))
                elif isinstance(loaded, dict):
                    samples.append(path)
            if samples:
                return samples

        latents_root = self.root / self.args.latents_dir
        conditions_root = self.root / self.args.conditions_dir
        latent_files = self._glob_pt(latents_root)
        pairs = []
        for latent_path in latent_files:
            rel = latent_path.relative_to(latents_root)
            cond_path = conditions_root / rel
            if not cond_path.exists() and latent_path.name.startswith("latent_"):
                cond_path = conditions_root / rel.with_name(f"condition_{latent_path.stem[7:]}.pt")
            if cond_path.exists():
                pairs.append((latent_path, cond_path))
        if pairs:
            return pairs
        raise ValueError(f"No DiT precomputed samples found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_cached(self, path: Path) -> Any:
        if self._cache_path != path:
            self._cache_path = path
            self._cache_obj = torch.load(path, map_location="cpu", weights_only=False)
        return self._cache_obj

    def _map_condition_keys(self, item: dict[str, Any]) -> dict[str, Any]:
        for src, dst in self.args.condition_key_map.items():
            if src in item and dst not in item:
                item[dst] = item.pop(src)
        return item

    def _load_manifest_paths(self, item: dict[str, Any]) -> dict[str, Any]:
        return {key: _maybe_load_pt_value(value, self.root) for key, value in item.items()}

    @staticmethod
    def _normalize_precomputed_item(item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        out: dict[str, Any] = {}

        latents = item.pop("latents", None)
        if isinstance(latents, dict):
            for candidate in ("latents", "latent", "video_latent", "hidden_states"):
                if candidate in latents:
                    out["latents"] = latents[candidate]
                    break
            for key, value in latents.items():
                if key not in {"latents", "latent", "video_latent", "hidden_states"}:
                    out.setdefault(key, value)
        elif latents is not None:
            out["latents"] = latents

        conditions = item.pop("conditions", None)
        if isinstance(conditions, dict):
            out.update(conditions)
        elif conditions is not None:
            out["conditions"] = conditions

        out.update(item)
        aliases = {
            "prompt_embeds": "encoder_hidden_states",
            "prompt_attention_mask": "encoder_attention_mask",
            "prompt_mask": "encoder_attention_mask",
            "timestep": "timesteps",
            "target": "training_target",
            "video_target_velocity": "training_target",
            "video_latent": "latents",
        }
        for src, dst in aliases.items():
            if src in out and dst not in out:
                out[dst] = out.pop(src)
        return out

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        if isinstance(sample, tuple) and len(sample) == 2 and isinstance(sample[0], Path) and isinstance(sample[1], int):
            loaded = self._load_cached(sample[0])
            item = loaded[sample[1]]
        elif isinstance(sample, tuple) and len(sample) == 2:
            latent_path, cond_path = sample
            latent_data = torch.load(latent_path, map_location="cpu", weights_only=False)
            cond_data = torch.load(cond_path, map_location="cpu", weights_only=False)
            item = {"latents": latent_data, "conditions": cond_data}
        elif isinstance(sample, Path):
            item = self._load_cached(sample)
        else:
            item = dict(sample)
        if not isinstance(item, dict):
            item = {"latents": item}
        item = self._load_manifest_paths(item)
        item = self._normalize_precomputed_item(item)
        return self._map_condition_keys(_flatten_item(item))

    def collate_fn(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        return dit_collate_fn(features)

from __future__ import annotations

import logging
from pathlib import Path
from functools import partial
from typing import Callable, Optional

import torch
from mindspeed.fsdp.utils.log import print_rank

from mindspeed_mm.config.config_manager import ConfigManager
from mindspeed_mm.fsdp.data import build_mm_dataloader, build_mm_dataset
from mindspeed_mm.fsdp.data.dataloader.dataloader import PrefetchGradAccDataLoader
from mindspeed_mm.fsdp.distributed.fully_shard_parallel import fully_shard_parallel_modules
from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
from mindspeed_mm.fsdp.distributed.torch_parallelize import ParallelApplier
from mindspeed_mm.fsdp.features.apply_features import FeaturesApplier
from mindspeed_mm.fsdp.models.modelhub import ModelHub
from mindspeed_mm.fsdp.tasks.dit.arguments import DiTArguments
from mindspeed_mm.fsdp.tasks.dit.components import DiTConditioningManager, DiTTrainingModel
from mindspeed_mm.fsdp.tasks.dit.train_engine import DiTOfflineEmbeddingEngine, DiTTrainEngine
from mindspeed_mm.fsdp.tools.memory_profiler import memory_profiler
from mindspeed_mm.fsdp.train.trainer import Trainer
from mindspeed_mm.fsdp.utils.lora_weight_manager import LoraWeightManager
from mindspeed_mm.fsdp.utils.utils import to_empty_if_needed, init_model_weights
from mindspeed_mm.fsdp.utils.device import get_device_type

logger = logging.getLogger(__name__)


class DiTTrainer(Trainer):
    def __init__(
        self,
        args: DiTArguments,
        model_provider: Optional[Callable] = None,
        dataloader_provider: Optional[Callable] = None,
    ):
        self.args = args
        self.initialize()

        self.model_parallel_applier = ParallelApplier(args.parallel, args.training)
        self.model_features_applier = FeaturesApplier(args.features)
        memory_profiler.reset(args.tools.memory_profile)
        self.lora_weight_manager = None
        self._validate_dit_configuration()

        self.model = self.get_model(model_provider)
        dataloader_result = self.get_dataloader() if dataloader_provider is None else dataloader_provider(args)
        self.train_dataloader = dataloader_result[0] if isinstance(dataloader_result, tuple) else dataloader_result
        self.val_dataloader = dataloader_result[1] if isinstance(dataloader_result, tuple) else None

        if args.dit.training_task == "offline_embedding":
            save_dir = args.dit.offline_embedding_save_dir
            if save_dir is None:
                data_root = getattr(args.data.dataset_param.basic_parameters, "dataset_dir", "dit_offline_embeddings")
                save_dir = str(Path(data_root) / "dit_offline_embeddings")
            self.trainer = DiTOfflineEmbeddingEngine(
                args=args,
                train_dataloader=self.train_dataloader,
                model=self.model,
                save_dir=save_dir,
                max_items_per_shard=args.dit.offline_embedding_max_items_per_shard,
            )
            return

        self.checkpointer = self.get_checkpointer()
        self._validate_and_set_train_iters(args)
        self.optimizer = self.get_optimizer()
        self.lr_scheduler = self.get_scheduler()

        if args.training.quantization_plan.recipe_name:
            self.model_features_applier.apply_optimizer_hook(self.model, self.optimizer)

        self.trainer = DiTTrainEngine(
            args,
            self.train_dataloader,
            self.model,
            self.optimizer,
            self.lr_scheduler,
            self.checkpointer,
            val_dataloader=self.val_dataloader,
            lora_weight_manager=self.lora_weight_manager,
        )

    def _validate_dit_configuration(self) -> None:
        dit_args = self.args.dit
        condition_specs = [
            DiTConditioningManager.normalize_condition_spec(spec)
            for spec in dit_args.condition_models
        ]

        if dit_args.training_task == "online_training" and dit_args.vae.mode == "offline":
            raise ValueError("`dit.training_task=online_training` requires `dit.vae.mode` to be online.")

        if dit_args.training_task == "offline_embedding" and dit_args.vae.mode == "offline" and not condition_specs:
            raise ValueError(
                "`offline_embedding` needs at least one condition model or an online VAE to produce embeddings."
            )

        for spec in condition_specs:
            if spec.fsdp_group and not spec.fsdp_enabled:
                raise ValueError(
                    f"`condition_models.{spec.name}.fsdp_group` is set but `fsdp_enabled` is false."
                )
        if dit_args.vae.fsdp_group and not dit_args.vae.fsdp_enabled:
            raise ValueError("`dit.vae.fsdp_group` is set but `dit.vae.fsdp_enabled` is false.")
        if dit_args.vae.parallel_group_size and dit_args.vae.trainable:
            raise NotImplementedError(
                "`dit.vae.parallel_group_size` reserves execution on a VAE-only subset of ranks, but the "
                "first DiT path only supports named FSDP communication domains for modules that run on all ranks. "
                "Set `parallel.named_parallel_groups.<name>.group_size` with `dit.vae.fsdp_group=<name>` for "
                "a separate FSDP reduction domain, or keep the VAE frozen/offline."
            )

    def get_foundation_model(self):
        if self.args.dit.training_task == "offline_embedding":
            return None
        return ModelHub.build(self.args.model, self.args.features, self.args.training)

    def _add_frozen_condition_modules_to_ignored_plan(self, model: DiTTrainingModel) -> None:
        ignored = list(self.args.parallel.fsdp_plan.ignored_modules or [])
        for name in model.conditioning.frozen_module_names():
            if name not in ignored:
                ignored.append(name)
        self.args.parallel.fsdp_plan.ignored_modules = ignored

    def _add_trainable_condition_modules_to_fsdp_plan(self, model: DiTTrainingModel) -> None:
        apply_modules = list(self.args.parallel.fsdp_plan.apply_modules or [])
        excluded = {name for name, _ in model.conditioning.named_fsdp_module_specs()}
        for name in model.conditioning.trainable_module_names():
            if name in excluded:
                continue
            if name not in apply_modules:
                apply_modules.append(name)
        self.args.parallel.fsdp_plan.apply_modules = apply_modules

    def _apply_named_fsdp_domains(self, model: DiTTrainingModel) -> None:
        ps = get_parallel_state()
        named_modules = dict(model.named_modules())
        named_fsdp_modules = model.conditioning.named_fsdp_module_specs()
        ignored = list(self.args.parallel.fsdp_plan.ignored_modules or [])

        for module_name, group_name in named_fsdp_modules:
            module = named_modules.get(module_name)
            if module is None:
                raise RuntimeError(f"Cannot find DiT module `{module_name}` for named FSDP group `{group_name}`.")
            fsdp_plan = self.args.parallel.fsdp_plan.model_copy(deep=True)
            fsdp_plan.apply_modules = []
            fsdp_plan.ignored_modules = []
            fully_shard_parallel_modules(
                module,
                ps.get_named_fsdp_device_mesh(group_name),
                fsdp_plan,
                self.args.training,
            )
            if module_name not in ignored:
                ignored.append(module_name)

        self.args.parallel.fsdp_plan.ignored_modules = ignored

    def get_model(self, model_provider=None):
        args = self.args
        dit_model = self.get_foundation_model() if model_provider is None else model_provider()
        conditioning = DiTConditioningManager(args.dit)
        model = DiTTrainingModel(dit_model=dit_model, conditioning=conditioning, dit_args=args.dit)
        self._add_frozen_condition_modules_to_ignored_plan(model)
        self._add_trainable_condition_modules_to_fsdp_plan(model)

        if args.dit.training_task == "offline_embedding":
            model.to(get_device_type())
            return model

        if args.training.lora.enable:
            model = self.enable_lora(model)

        self.model_features_applier.pre_fully_shard_apply(model)
        self._apply_named_fsdp_domains(model)
        model = self.model_parallel_applier(model)
        self.model_features_applier.post_fully_shard_apply(model)

        if args.training.init_model_with_meta_device:
            device = "cpu" if args.parallel.fsdp_plan.cpu_offload else get_device_type()
            if args.training.load is None and args.training.load_rank0_and_broadcast:
                raise ValueError(
                    "Must set `training.load` when `training.load_rank0_and_broadcast` is True."
                )
            if args.training.load is None and (not args.training.load_rank0_and_broadcast or args.training.lora.enable):
                to_empty_if_needed(model, device=device)
                init_model_weights(model)
            else:
                to_empty_if_needed(model, device=device)

        if args.training.lora.enable:
            self.lora_weight_manager = LoraWeightManager(model)
            self.lora_weight_manager.verify_lora_weights()

        return model

    def get_dataloader(self):
        args = self.args
        print_rank(logger.info, "Prepare DiT data")
        data_config = args.data
        ps = get_parallel_state()
        generator = torch.Generator()
        generator.manual_seed(args.training.seed)
        datasets = build_mm_dataset(data_config.dataset_param)
        if isinstance(datasets, tuple):
            train_dataset = datasets[0]
            val_dataset = datasets[1] if len(datasets) > 1 else None
        else:
            train_dataset, val_dataset = datasets, None

        val_enabled = args.training.val_interval > 0
        val_dataset_param = data_config.val_dataset_param if val_enabled else None
        if val_enabled and val_dataset_param is not None:
            val_dataset = build_mm_dataset(val_dataset_param)
            if isinstance(val_dataset, tuple):
                val_dataset = val_dataset[0]

        dataloader_param = data_config.dataloader_param.to_dict()
        dataloader_param.update({"batch_size": args.training.micro_batch_size, "seed": args.training.seed})
        build_dataloader = partial(
            build_mm_dataloader,
            dataloader_param=dataloader_param,
            process_group=ps.get_dp_group(),
            dataset_param=data_config.dataset_param,
            model=self.model,
            generator=generator,
        )
        train_dataloader = build_dataloader(train_dataset)

        if args.features.loss_cfg.loss_type == "per_token_loss":
            train_dataloader = PrefetchGradAccDataLoader(
                train_dataloader, grad_acc_step=args.training.gradient_accumulation_steps
            )

        val_dataloader = None
        if val_enabled and val_dataset is not None:
            val_param = data_config.dataloader_param.to_dict()
            val_param.update(
                {
                    "batch_size": args.training.val_micro_batch_size or args.training.micro_batch_size,
                    "seed": args.training.seed,
                    "shuffle": False,
                    "drop_last": False,
                }
            )
            if val_param.get("sampler_type") == "BaseRandomBatchSampler":
                raise ValueError(
                    "Validation requires drop_last=False, but BaseRandomBatchSampler does not support "
                    "drop_last=False yet. Please use a sampler that supports keeping the tail batch for validation."
                )
            val_build_dataloader = partial(
                build_mm_dataloader,
                dataloader_param=val_param,
                process_group=ps.get_dp_group(),
                dataset_param=val_dataset_param or data_config.dataset_param,
                model=self.model,
                generator=generator,
            )
            val_dataloader = val_build_dataloader(val_dataset)
        if val_enabled and val_dataloader is None:
            raise ValueError(
                "`val_interval > 0` but no validation dataloader is found. "
                "Please set `data.val_dataset_param` or make build_mm_dataset return "
                "(train_dataset, val_dataset)."
            )
        return train_dataloader, val_dataloader


if __name__ == "__main__":
    arguments = ConfigManager(config_class=DiTArguments).load_and_parse()
    trainer = DiTTrainer(args=arguments)
    trainer.train()

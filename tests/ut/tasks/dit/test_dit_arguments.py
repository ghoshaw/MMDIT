from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[4]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class TestDiTArguments(unittest.TestCase):
    def test_dit_arguments_exposes_required_public_blocks(self):
        text = _read("mindspeed_mm/fsdp/tasks/dit/arguments.py")

        for name in (
            "class DiTArguments",
            "class DiTTaskArguments",
            "class DiTConditionModelArguments",
            "class DiTVAEArguments",
            "class DiTAudioArguments",
        ):
            self.assertIn(name, text)

        for field in (
            "training_task",
            "condition_models",
            "offline_embedding_save_dir",
            "offline_embedding_keep_keys",
            "online_training",
            "offline_training",
            "offline_embedding",
            "online_trainable",
        ):
            self.assertIn(field, text)

    def test_dit_trainer_reuses_existing_engine_and_parallel_components(self):
        text = _read("mindspeed_mm/fsdp/tasks/dit/trainer.py")

        self.assertIn("class DiTTrainer(Trainer)", text)
        self.assertIn("model_provider: Optional[Callable] = None", text)
        self.assertIn("dataloader_provider: Optional[Callable] = None", text)
        self.assertIn("self.get_model(model_provider)", text)
        self.assertIn("dataloader_provider(args)", text)
        self.assertIn("ParallelApplier", text)
        self.assertIn("FeaturesApplier", text)
        self.assertIn("ModelHub.build", text)
        self.assertIn("DiTTrainEngine", text)
        self.assertIn("DiTOfflineEmbeddingEngine", text)
        self.assertIn("named FSDP communication domains", text)
        self.assertNotIn("_DIT_BUILTIN_PLUGINS", text)
        self.assertNotIn("_import_builtin_plugins", text)
        self.assertNotIn("import_plugin", text)
        self.assertIn("fully_shard_parallel_modules", text)

    def test_dit_dataloader_uses_seeded_generator(self):
        text = _read("mindspeed_mm/fsdp/tasks/dit/trainer.py")

        self.assertIn("generator = torch.Generator()", text)
        self.assertIn("generator.manual_seed(args.training.seed)", text)
        self.assertIn("generator=generator", text)

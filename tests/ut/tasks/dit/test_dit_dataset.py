from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[4]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class TestDiTDataset(unittest.TestCase):
    def test_dit_dataset_registers_expected_dataset_types(self):
        text = _read("mindspeed_mm/fsdp/data/datasets/dit/dit_dataset.py")
        self.assertIn('@data_register.register("dit_raw")', text)
        self.assertIn('@data_register.register("dit_precomputed")', text)
        self.assertIn("dit_collate_fn", text)
        self.assertIn("condition_key_map", text)
        self.assertIn("_maybe_load_pt_value", text)
        self.assertIn("_load_manifest_paths", text)
        self.assertIn("prompt_embeds", text)
        self.assertIn("training_target", text)
        self.assertIn("latents", text)

    def test_dit_collator_is_registered(self):
        text = _read("mindspeed_mm/fsdp/data/dataloader/data_collator.py")
        self.assertIn('_register_data_collator(', text)
        self.assertIn('"dit"', text)
        self.assertIn("DataCollatorForDiT", text)

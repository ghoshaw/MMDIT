from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[4]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class TestWan2_2Diffusers(unittest.TestCase):
    def test_wan2_2_diffusers_registers_training_wrapper(self):
        text = _read(
            "mindspeed_mm/fsdp/models/wan2_2_diffusers/wan_transformer/modeling_wan_transformer.py"
        )

        self.assertIn('@model_register.register("wan2_2_diffusers")', text)
        self.assertIn("WanTransformer3DModel.from_pretrained", text)
        self.assertIn("use_cache", text)
        self.assertIn("_call_transformer", text)
        self.assertIn("timestep_seq", text)
        self.assertIn("Wan2_2DiffusersOutput(loss=", text)
        self.assertIn("WanMindSpeedAttnProcessor", text)
        self.assertNotIn("FlowMatchEulerDiscreteScheduler", text)

    def test_wan2_2_attention_adaptation_lives_in_transformer_modeling_file(self):
        text = _read("mindspeed_mm/fsdp/models/wan2_2_diffusers/wan_transformer/modeling_wan_transformer.py")

        self.assertIn("WanMindSpeedAttnProcessor", text)
        self.assertIn("encoder_hidden_states_image", text)
        self.assertIn("split_forward_gather_backward", text)
        self.assertIn("gather_forward_split_backward", text)
        self.assertIn("Ring Attention CP for diffusers Wan is not wired", text)

    def test_wan2_2_pipeline_flow_lives_in_condition_modeling_file(self):
        text = _read("mindspeed_mm/fsdp/models/wan2_2_diffusers/wan_condition/modeling_wan_condition.py")

        self.assertIn("class WanDiTPipelineCondition", text)
        self.assertIn("FlowMatchEulerDiscreteScheduler", text)
        self.assertIn("scale_noise", text)
        self.assertIn('"hidden_states"', text)
        self.assertIn('"training_target"', text)

    def test_wan2_2_uses_veomni_style_subpackages(self):
        root = ROOT / "mindspeed_mm/fsdp/models/wan2_2_diffusers"

        self.assertTrue((root / "wan_transformer").is_dir())
        self.assertTrue((root / "wan_condition").is_dir())
        self.assertTrue((root / "wan_transformer/modeling_wan_transformer.py").is_file())
        self.assertTrue((root / "wan_condition/modeling_wan_condition.py").is_file())
        self.assertFalse((root / "wan_transformer/modeling_wan2_2_diffusers.py").exists())
        self.assertFalse((root / "wan_transformer/patch.py").exists())
        self.assertFalse((root / "modeling_wan2_2_diffusers.py").exists())
        self.assertFalse((root / "patch.py").exists())

        init_text = _read("mindspeed_mm/fsdp/models/wan2_2_diffusers/__init__.py")
        self.assertIn("from .wan_transformer import Wan2_2DiffusersForTraining", init_text)
        self.assertIn("from .wan_condition import DiTConditioningManager", init_text)

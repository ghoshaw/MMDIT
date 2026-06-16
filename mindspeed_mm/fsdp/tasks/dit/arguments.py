from dataclasses import field
from typing import Any, List, Literal, Optional

from mindspeed_mm.config.arguments.base_args import BaseArguments
from mindspeed_mm.fsdp.params.argument import Arguments


class DiTConditionModelArguments(BaseArguments):
    name: str = field(default="text")
    type: Literal["umt5", "mt5", "t5", "custom"] = field(default="umt5")
    model_name_or_path: Optional[str] = field(default=None)
    tokenizer_name_or_path: Optional[str] = field(default=None)
    trainable: bool = field(default=False)
    fsdp_enabled: bool = field(default=False)
    fsdp_group: Optional[str] = field(default=None)
    output_key: str = field(default="last_hidden_state")
    input_key: str = field(default="prompt")
    attention_mask_key: str = field(default="encoder_attention_mask")
    hidden_states_key: str = field(default="encoder_hidden_states")
    max_sequence_length: int = field(default=512)
    trust_remote_code: bool = field(default=False)
    dtype: str = field(default="bf16")


class DiTVAEArguments(BaseArguments):
    mode: Literal["offline", "online_frozen", "online_trainable"] = field(default="offline")
    model_name_or_path: Optional[str] = field(default=None)
    subfolder: str = field(default="vae")
    trainable: bool = field(default=False)
    fsdp_enabled: bool = field(default=False)
    fsdp_group: Optional[str] = field(default=None)
    parallel_group_size: int = field(default=0)
    input_key: str = field(default="video")
    latents_key: str = field(default="latents")
    dtype: str = field(default="fp32")
    sample: bool = field(default=False)
    normalize_latents: bool = field(default=True)


class DiTAudioArguments(BaseArguments):
    enabled: bool = field(default=False)
    input_key: str = field(default="audio")
    latents_key: str = field(default="audio_latents")
    hidden_states_key: str = field(default="audio_encoder_hidden_states")


class DiTTaskArguments(BaseArguments):
    training_task: Literal["online_training", "offline_training", "offline_embedding"] = field(
        default="offline_training"
    )
    condition_models: List[Any] = field(default_factory=list)
    vae: DiTVAEArguments = field(default_factory=DiTVAEArguments)
    latent_policy: str = field(default="flow_matching")
    loss_target: str = field(default="velocity")
    offline_embedding_save_dir: Optional[str] = field(default=None)
    offline_embedding_max_items_per_shard: int = field(default=1000)
    offline_embedding_keep_keys: List[str] = field(
        default_factory=lambda: [
            "sample_index",
            "id",
            "prompt",
            "video_path",
            "latents",
            "encoder_hidden_states",
            "encoder_attention_mask",
            "audio_latents",
            "audio_encoder_hidden_states",
        ]
    )
    audio: DiTAudioArguments = field(default_factory=DiTAudioArguments)

    def model_post_init(self, __context):
        if self.vae.mode == "online_trainable":
            self.vae.trainable = True
        if self.training_task == "offline_embedding" and self.offline_embedding_save_dir is None:
            # The trainer can derive a default from the dataset path. Keep this as None here
            # so YAMLs can omit the field without changing existing config loading behavior.
            return


class DiTArguments(Arguments):
    dit: DiTTaskArguments = field(default_factory=DiTTaskArguments)

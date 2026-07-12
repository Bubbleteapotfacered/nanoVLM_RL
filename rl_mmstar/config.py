from dataclasses import dataclass


@dataclass
class RLConfig:
    model_path: str
    data_path: str
    output_dir: str = "checkpoints/mmstar_rl"
    device: str = "cuda"
    ref_device: str | None = None

    algorithm: str = "gspo"  # "gspo" or "dapo"
    max_steps: int = 100
    batch_size: int = 1
    group_size: int = 4
    group_micro_size: int = 0
    max_new_tokens: int = 32

    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9

    lr_projector: float = 1e-5
    lr_decoder: float = 5e-6
    freeze_projector: bool = False
    freeze_decoder: bool = False
    train_vision: bool = False
    lr_vision: float = 1e-6

    clip_low: float = 0.2
    clip_high: float = 0.2
    dapo_clip_high: float = 0.28
    entropy_coef: float = 0.0
    kl_beta: float = 0.0
    ref_model_path: str | None = None

    dynamic_sampling: bool = True
    min_group_reward_std: float = 1e-6
    unparseable_reward: float = -0.25
    length_penalty_after: int = 16
    length_penalty: float = 0.02

    save_every: int = 50
    seed: int = 0
    shuffle_data: bool = True

from pathlib import Path

import torch

from data_preprocessing import format_input_musique, read_parquet
from generate import Generator_Qwen_3
from prompts import get_base_prompt
from qwen3 import Qwen_3_Model, get_qwen3_config
from reinforcement_learning import TrainerGRPO
from utils import get_device

HYPERPARAMETERS = {
    "steps": 1,
    "learning_rate": 1e-5,
    "max_token_length": 512,
    "num_rollouts": 2,
    "inner_epochs": 2,
    "temperature": 0.9,
    "top_k": 50,
    "top_p": 0.9,
    "freq_checkpoint": None,
    "freq_logs": 1,
    "grad_clip": 1.0,
    "model_name": "qwen_3_0.6b",
    "progress_update_freq": 1,
    "print_metrics": True,
    "clip_epsilon": 10,
    "kl_coefficient": 0.001,
    "skip_zero_advantage": False,
}

if __name__ == "__main__":
    config = get_qwen3_config("0.6B")

    model = Qwen_3_Model(**config)

    device = get_device()
    model.to(device)

    checkpoint_path = Path("checkpoints") / "qwen3_0.6b_base.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state_dict = torch.load(checkpoint_path, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    model.load_state_dict(state_dict)

    # model = torch.compile(model)

    generator = Generator_Qwen_3(
        model=model,
        num_layers=config["num_layers"],
        tokenizer_file_path=Path("qwen3") / "tokenizer" / "qwen_3_base_tokenizer.json",
        model_type="base",
        apply_chat_template=False,
        add_generation_prompt=False,
        add_thinking=False,
    )

    musique_train = read_parquet(
        path=Path("data") / "musique", file_name="train.parquet"
    )
    musique_train_formatted = format_input_musique(musique_train)

    for i, entry in enumerate(musique_train_formatted):
        musique_train_formatted[i]["prompt"] = get_base_prompt(entry["prompt"])

    optimizer = torch.optim.AdamW(model.parameters(), HYPERPARAMETERS["learning_rate"])

    trainer = TrainerGRPO(
        model=model,
        optimizer=optimizer,
        generator=generator,
        device=device,
    )

trainer.train(
    data=musique_train_formatted,
    steps=HYPERPARAMETERS["steps"],
    num_rollouts=HYPERPARAMETERS["num_rollouts"],
    inner_epochs=HYPERPARAMETERS["inner_epochs"],
    max_token_length=HYPERPARAMETERS["max_token_length"],
    temperature=HYPERPARAMETERS["temperature"],
    top_k=HYPERPARAMETERS["top_k"],
    top_p=HYPERPARAMETERS["top_p"],
    clip_epsilon=HYPERPARAMETERS["clip_epsilon"],
    freq_checkpoint=HYPERPARAMETERS["freq_checkpoint"],
    freq_logs=HYPERPARAMETERS["freq_logs"],
    grad_clip=HYPERPARAMETERS["grad_clip"],
    model_name=HYPERPARAMETERS["model_name"],
    progress_update_freq=HYPERPARAMETERS["progress_update_freq"],
    print_metrics=HYPERPARAMETERS["print_metrics"],
    kl_coefficient=HYPERPARAMETERS["kl_coefficient"],
    skip_zero_advantage=HYPERPARAMETERS["skip_zero_advantage"],
)

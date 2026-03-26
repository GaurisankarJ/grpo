# Reinforcement Learning Verifiable Rewards with GRPO

This project implements **Reinforcement Learning (RL) Verifiable Rewards** using **GRPO**.

## Setup (Conda, Python 3.11)

1. Create the environment:
```bash
conda create -n grpo311 python=3.11 -y
```

2. Activate it:
```bash
conda activate grpo311
```

3. Install dependencies:
```bash
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## Tests

From the repo root (with `grpo311` activated):
Run every test in the repository:

```bash
python -m pytest -q
python -m pytest -vv -rP

python -m pytest --cov -q
```

### W&B Setup (optional)

```bash
python -m pip install wandb
wandb login
python -m scripts.fine_tune_instruction --train --wandb --wandb_project grpo
```

### Run W&B Locally

```bash
# 1) Start Docker Desktop/daemon first.

# 2) If container already exists, start it:
docker start wandb-local

# 3) If you need a fresh container, recreate it:
docker rm -f wandb-local
docker run --platform linux/amd64 -d -v wandb:/vol -p 8080:8080 --name wandb-local wandb/local

# 4) Verify it is running:
docker ps -a | grep wandb-local
docker logs -f wandb-local

# 5) Point wandb CLI/SDK to local server and login:
export WANDB_BASE_URL=http://localhost:8080
wandb login --host http://localhost:8080

# 6) Run training against local server:
python -m scripts.fine_tune_instruction --train --wandb --wandb_entity omega --wandb_project grpo
```

### GRPO Example

```bash
python -m scripts.grpo_train \
  --steps 1 \
  --learning_rate 1e-5 \
  --weight_decay 0.01 \
  --max_token_length 512 \
  --num_rollouts 2 \
  --inner_epochs 2 \
  --temperature 0.9 \
  --top_k 50 \
  --top_p 0.9 \
  --freq_checkpoint none \
  --freq_logs 1 \
  --grad_clip 1.0 \
  --progress_update_freq 1 \
  --print_metrics \
  --clip_epsilon 10 \
  --kl_coefficient 0.001 \
  --no-skip_zero_advantage \
  --no-lora \
  --lora_alpha 16 \
  --lora_rank 16 \
  --no-wandb \
  --wandb_project grpo \
  --wandb_run_name grpo \
  --wandb_entity omega \
  --wandb_tags grpo \
  --no-wandb_artifacts \
  --no-watch_model \
  --seed 42 \
  --model_name qwen_3_0.6b \
  --model_size 0.6B \
  --model_type base \
  --tokenizer_name qwen_3_base_tokenizer.json \
  --checkpoint_name qwen3_0.6b_base \
  --no-apply_chat_template \
  --no-add_generation_prompt \
  --no-add_thinking \
  --dataset_file_name train.parquet
```

## CLI Arguments (`scripts.grpo_train`)

Boolean flags use `BooleanOptionalAction`, so you can pass either `--flag` or `--no-flag`.

### Optimization / GRPO core

- `--steps`  
  Meaning: number of GRPO steps to run.  
  Default: `1`  
  Example: `--steps 500`

- `--learning_rate`  
  Meaning: AdamW learning rate.  
  Default: `1e-5`  
  Example: `--learning_rate 5e-6`

- `--weight_decay`  
  Meaning: AdamW weight decay.  
  Default: `0.01`  
  Example: `--weight_decay 0.05`

- `--num_rollouts`  
  Meaning: number of sampled rollouts per prompt per step.  
  Default: `2`  
  Example: `--num_rollouts 4`

- `--inner_epochs`  
  Meaning: number of optimization passes per step.  
  Default: `2`  
  Example: `--inner_epochs 3`

- `--clip_epsilon`  
  Meaning: PPO clipping epsilon.  
  Default: `10`  
  Example: `--clip_epsilon 5`

- `--kl_coefficient`  
  Meaning: KL penalty coefficient (set to `0` to disable KL penalty).  
  Default: `0.001`  
  Example: `--kl_coefficient 0.01`

- `--skip_zero_advantage` / `--no-skip_zero_advantage`  
  Meaning: skip optimization when all advantages are zero.  
  Default: `False`  
  Example: `--skip_zero_advantage`

### Generation / sampling

- `--max_token_length`  
  Meaning: max generated token length per rollout.  
  Default: `512`  
  Example: `--max_token_length 1024`

- `--temperature`  
  Meaning: sampling temperature for rollouts.  
  Default: `0.9`  
  Example: `--temperature 0.7`

- `--top_k`  
  Meaning: top-k sampling cutoff.  
  Default: `50`  
  Example: `--top_k 40`

- `--top_p`  
  Meaning: nucleus sampling cutoff.  
  Default: `0.9`  
  Example: `--top_p 0.95`

### Logging / checkpoints / run behavior

- `--freq_checkpoint`  
  Meaning: save checkpoint every N steps (`none` disables periodic checkpointing).  
  Default: `None`  
  Example: `--freq_checkpoint 50`

- `--freq_logs`  
  Meaning: save CSV metrics every N steps.  
  Default: `1`  
  Example: `--freq_logs 10`

- `--grad_clip`  
  Meaning: gradient clipping max norm (`<= 0` disables clipping).  
  Default: `1.0`  
  Example: `--grad_clip 0.5`

- `--progress_update_freq`  
  Meaning: tqdm/progress update interval in steps.  
  Default: `1`  
  Example: `--progress_update_freq 5`

- `--print_metrics` / `--no-print_metrics`  
  Meaning: print per-step metrics to console.  
  Default: `True`  
  Example: `--no-print_metrics`

- `--seed`  
  Meaning: random seed for reproducibility.  
  Default: `42`  
  Example: `--seed 1234`

### LoRA

- `--lora` / `--no-lora`  
  Meaning: enable LoRA adapters on linear layers.  
  Default: `False`  
  Example: `--lora`

- `--lora_alpha`  
  Meaning: LoRA alpha scaling.  
  Default: `16`  
  Example: `--lora_alpha 32`

- `--lora_rank`  
  Meaning: LoRA rank.  
  Default: `16`  
  Example: `--lora_rank 8`

### W&B

- `--wandb` / `--no-wandb`  
  Meaning: enable/disable Weights & Biases logging.  
  Default: `False`  
  Example: `--wandb`

- `--wandb_project`  
  Meaning: W&B project name.  
  Default: `grpo`  
  Example: `--wandb_project grpo-experiments`

- `--wandb_run_name`  
  Meaning: W&B run display name.  
  Default: `grpo_train_001`  
  Example: `--wandb_run_name run_a100_lr1e5`

- `--wandb_entity`  
  Meaning: W&B entity (user or team).  
  Default: `gaurisankarj1996-leiden-university`  
  Example: `--wandb_entity omega`

- `--wandb_tags`  
  Meaning: optional list of W&B tags.  
  Default: `["grpo"]`  
  Example: `--wandb_tags grpo baseline debug`

- `--wandb_artifacts` / `--no-wandb_artifacts`  
  Meaning: upload dataset/checkpoint artifacts to W&B.  
  Default: `False`  
  Example: `--wandb_artifacts`

- `--watch_model` / `--no-watch_model`  
  Meaning: enable/disable `wandb.watch(...)` parameter/gradient hook logging.  
  Default: `False`  
  Example: `--watch_model`

### Model / tokenizer / data inputs

- `--model_name`  
  Meaning: model/run label used in outputs/checkpoints.  
  Default: `qwen_3_0.6b`  
  Example: `--model_name qwen_3_0.6b_grpo_run1`

- `--model_size`  
  Meaning: size key passed to model config loader.  
  Default: `0.6B`  
  Example: `--model_size 0.6B`

- `--model_type`  
  Meaning: model type for generator/tokenizer behavior.  
  Default: `base`  
  Example: `--model_type base`

- `--tokenizer_name`  
  Meaning: tokenizer JSON filename under `qwen3/tokenizer`.  
  Default: `qwen_3_base_tokenizer.json`  
  Example: `--tokenizer_name qwen_3_base_tokenizer.json`

- `--checkpoint_name`  
  Meaning: checkpoint basename loaded from `checkpoints/<checkpoint_name>.pth`.  
  Default: `qwen3_0.6b_base`  
  Example: `--checkpoint_name qwen3_0.6b_instruct`

- `--apply_chat_template` / `--no-apply_chat_template`  
  Meaning: apply chat template in tokenizer/generation pipeline.  
  Default: `False`  
  Example: `--apply_chat_template`

- `--add_generation_prompt` / `--no-add_generation_prompt`  
  Meaning: include generation prompt tokens.  
  Default: `False`  
  Example: `--add_generation_prompt`

- `--add_thinking` / `--no-add_thinking`  
  Meaning: include thinking tags/tokens (if supported).  
  Default: `False`  
  Example: `--add_thinking`

- `--dataset_file_name`  
  Meaning: parquet filename under `data/musique`.  
  Default: `train.parquet`  
  Example: `--dataset_file_name train.parquet`


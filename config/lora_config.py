import torch
from transformers import BitsAndBytesConfig
from peft import LoraConfig

HF_MODEL = "EleutherAI/gpt-neox-20b"

BNBCONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

LORA_CONFIG = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["query_key_value"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

TRAINING_ARGS = {
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "warmup_steps": 2,
    "max_steps": 5,
    "learning_rate": 2e-8,
    "fp16": True,
    "logging_steps": 1,
    "output_dir": "outputs",
    "optim": "paged_adamw_8bit",
}
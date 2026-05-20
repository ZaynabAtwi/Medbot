from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import prepare_model_for_kbit_training, get_peft_model
from config.lora_config import HF_MODEL, BNBCONFIG, LORA_CONFIG


def load_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL,
        quantization_config=BNBCONFIG,
        device_map={"": 0},
    )

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LORA_CONFIG)

    return model, tokenizer


def print_trainable_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable} | Total: {total} | %: {100 * trainable / total:.4f}")
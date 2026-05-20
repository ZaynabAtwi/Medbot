from peft import LoraConfig, get_peft_model
from model.loader import load_model_and_tokenizer


def run_inference(prompt: str):
    model, tokenizer = load_model_and_tokenizer()

    lora_config = LoraConfig.from_pretrained("outputs")
    model = get_peft_model(model, lora_config)

    device = "cuda:0"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(**inputs, max_new_tokens=40)
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))


if __name__ == "__main__":
    run_inference("The role of artificial intelligence in healthcare is")
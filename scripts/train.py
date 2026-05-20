from model.loader import load_model_and_tokenizer, print_trainable_parameters
from data.dataset import get_dataset
from model.trainer import build_trainer

def main():
    model, tokenizer = load_model_and_tokenizer()
    print_trainable_parameters(model)

    data = get_dataset(tokenizer)
    trainer = build_trainer(model, tokenizer, data["train"])
    trainer.train()

    model.save_pretrained("outputs")
    print("Model saved to outputs/")

if __name__ == "__main__":
    main()
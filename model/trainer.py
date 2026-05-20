import transformers
from config.lora_config import TRAINING_ARGS


def build_trainer(model, tokenizer, train_dataset):
    model.config.use_cache = False

    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_dataset,
        args=transformers.TrainingArguments(**TRAINING_ARGS),
        data_collator=transformers.DataCollatorForLanguageModeling(
            tokenizer, mlm=False
        ),
    )
    return trainer
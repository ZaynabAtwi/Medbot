from datasets import load_dataset


def get_dataset(tokenizer):
    data = load_dataset("medalpaca/medical_meadow_wikidoc_patient_information")
    data = data.map(
        lambda samples: tokenizer(samples["output"]),
        batched=True,
    )
    return data
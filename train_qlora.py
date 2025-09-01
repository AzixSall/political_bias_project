import json
import argparse
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

LABELS = ["Conservative", "Liberal", "Neutral"]

def build_prompt(text, label=None):
    instr = (
        "You are a media bias detector. Classify the political bias of the sentence.\n\n"
        f"Sentence:\n\"{text}\"\n\n"
        "Choose one label from: Conservative, Liberal, Neutral.\n"
        "Answer with just the label."
    )
    if label is None:
        return f"<|user|>\n{instr}\n<|assistant|>\n"
    else:
        return f"<|user|>\n{instr}\n<|assistant|>\n{label}"

def load_jsonl_to_dataset(path, tokenizer, max_length=384):
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(build_prompt(obj["text"], obj["bias"]))
    ds = Dataset.from_dict({"text": texts})
    def tok(batch):
        out = tokenizer(batch["text"], truncation=True, max_length=max_length, padding="max_length")
        out["labels"] = out["input_ids"].copy()
        return out
    ds = ds.map(tok, batched=True, remove_columns=["text"])
    return ds

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", default="data_prepared.jsonl")
    parser.add_argument("--base_model", default="facebook/opt-125m")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Preparing dataset ...")
    ds = load_jsonl_to_dataset(args.train_jsonl, tokenizer)

    print("Loading model ...")
    model = AutoModelForCausalLM.from_pretrained(args.base_model, load_in_4bit=True, device_map="auto")
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16, lora_alpha=32, target_modules=["q_proj","v_proj"], lora_dropout=0.05, bias="none"
    )
    model = get_peft_model(model, peft_config)

    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir="qlora-bias",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=2e-4,
        logging_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=True,
        optim="paged_adamw_32bit"
    )

    trainer = Trainer(
        model=model, args=training_args, train_dataset=ds, data_collator=data_collator
    )

    trainer.train()
    model.save_pretrained("qlora-bias-final")
    tokenizer.save_pretrained("qlora-bias-final")

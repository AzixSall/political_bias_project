import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np

# ---------------------------
# Config
# ---------------------------
MODEL_NAME = "facebook/opt-125m"   # small LLM classifier
DATA_PATH = "train.jsonl"          # preprocessed JSONL dataset
OUTPUT_DIR = "opt125m-bias-classifier"
NUM_EPOCHS = 3
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
LR = 2e-4
MAX_LENGTH = 512

# ---------------------------
# Dataset Loading
# ---------------------------
print("Loading dataset...")
dataset = load_dataset("json", data_files={"train": DATA_PATH})
train_dataset = dataset["train"]

# Inspect the first few examples
print("Inspecting the first 5 examples:")
for i, example in enumerate(train_dataset[:5]):
    print(f"Example {i}: {example}")

# Define label mappings
label2id = {"Liberal": 0, "Conservative": 1, "Neutral": 2}
id2label = {v: k for k, v in label2id.items()}
num_labels = len(label2id)

print(f"Number of labels: {num_labels}")
print(f"Label mapping: {label2id}")

# ---------------------------
# Model and Tokenizer Setup
# ---------------------------
print("Loading model & tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Use AutoModelForSequenceClassification for classification
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
    load_in_4bit=True,
    device_map="auto"
)

# Configure LoRA for classification
lora_config = LoraConfig(
    r=16,  # Increased rank for better stability
    lora_alpha=32,  # Increased alpha
    target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],  # More modules
    lora_dropout=0.1,  # Slightly higher dropout
    bias="none",
    task_type=TaskType.SEQ_CLS,
    inference_mode=False,  # Ensure training mode
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ---------------------------
# Data Preprocessing
# ---------------------------
def preprocess_function(examples):
    # Tokenize the text
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        padding=False,  # We'll pad dynamically
        max_length=MAX_LENGTH,
        return_tensors=None
    )
    
    # Convert string labels to integers
    labels = []
    for bias in examples["bias"]:
        if bias not in label2id:
            print(f"Warning: Unknown label '{bias}', skipping...")
            continue
        labels.append(label2id[bias])
    
    tokenized["labels"] = labels
    return tokenized

print("Preprocessing dataset...")
tokenized_dataset = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=train_dataset.column_names
)

print(f"Dataset size after preprocessing: {len(tokenized_dataset)}")

# ---------------------------
# Data Collator
# ---------------------------
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ---------------------------
# Metrics
# ---------------------------
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    accuracy = accuracy_score(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# ---------------------------
# Training Arguments
# ---------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    warmup_steps=100,
    learning_rate=LR,
    # Fix FP16 issues - try these options in order of preference:
    # Option 1: Use bf16 instead of fp16 (if your GPU supports it)
    bf16=torch.cuda.is_bf16_supported(),
    fp16=False,  # Disable fp16 to avoid the error
    # Option 2: If bf16 not supported, use fp16 with modified settings
    # fp16=True,
    # fp16_opt_level="O1",
    # dataloader_pin_memory=False,
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    eval_strategy="no",  # No validation set in this example
    load_best_model_at_end=False,
    report_to=None,  # Disable wandb/tensorboard logging
    # Additional stability settings
    max_grad_norm=1.0,  # Gradient clipping
    remove_unused_columns=False,
)

# ---------------------------
# Trainer Setup
# ---------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    eval_dataset=None,  # No validation set
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# ---------------------------
# Training
# ---------------------------
print("Starting training...")
trainer.train()

# ---------------------------
# Save Model
# ---------------------------
print("Saving model...")
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"Done! Model saved at {OUTPUT_DIR}")


import json
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import evaluate
import numpy as np
import argparse

LABELS = ["Conservative", "Liberal", "Neutral"]
LABEL2ID = {l:i for i,l in enumerate(LABELS)}

def load_jsonl(path):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            docs.append(obj)
    return docs

def prepare_dataset(jsonl_path, tokenizer, max_len=256):
    docs = load_jsonl(jsonl_path)
    texts = [d["text"] for d in docs]
    labels = [LABEL2ID[d["bias"]] for d in docs]
    ds = Dataset.from_dict({"text":texts, "label":labels})
    def tok(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_len)
    ds = ds.map(tok, batched=True)
    ds = ds.remove_columns(["text"]).with_format("torch")
    return ds

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", default="data_prepared.jsonl")
    parser.add_argument("--val_jsonl", default=None, help="optional validation jsonl (if not provided a split will be used)")
    parser.add_argument("--model_ckpt", default="distilbert-base-uncased")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_ckpt)
    if args.val_jsonl is None:
        # load and split
        docs = load_jsonl(args.train_jsonl)
        random_seed = 42
        np.random.seed(random_seed)
        idx = np.arange(len(docs))
        np.random.shuffle(idx)
        cut = int(0.9 * len(idx))
        train_docs = [docs[i] for i in idx[:cut]]
        val_docs   = [docs[i] for i in idx[cut:]]
        # write temporary files
        import tempfile, os, json
        tdir = tempfile.mkdtemp()
        train_path = os.path.join(tdir, "train.jsonl")
        val_path = os.path.join(tdir, "val.jsonl")
        with open(train_path, "w", encoding="utf-8") as f:
            for d in train_docs: f.write(json.dumps(d, ensure_ascii=False) + "\n")
        with open(val_path, "w", encoding="utf-8") as f:
            for d in val_docs: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    else:
        train_path = args.train_jsonl
        val_path = args.val_jsonl

    train_ds = prepare_dataset(train_path, tok)
    val_ds   = prepare_dataset(val_path, tok)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_ckpt, num_labels=len(LABELS),
                                                               id2label={i:l for i,l in enumerate(LABELS)},
                                                               label2id=LABEL2ID)

    metric_acc = evaluate.load("accuracy")
    metric_f1  = evaluate.load("f1")

    def compute_metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        return {
            "accuracy": metric_acc.compute(predictions=preds, references=p.label_ids)["accuracy"],
            "macro_f1": metric_f1.compute(predictions=preds, references=p.label_ids, average="macro")["f1"]
        }

    args_tr = TrainingArguments(
        output_dir="baseline-distilbert",
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=3,
        learning_rate=3e-5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=200
    )

    trainer = Trainer(model=model, args=args_tr, train_dataset=train_ds, eval_dataset=val_ds,
                      tokenizer=tok, compute_metrics=compute_metrics)

    trainer.train()
    print(trainer.evaluate())

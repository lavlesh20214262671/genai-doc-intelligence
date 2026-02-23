"""
Fine-tune DistilBERT for Document Classification
Categories: Legal, Finance, Medical, Technical, News, Other

Usage:
    python finetune_distilbert.py --data_path ./data/train.csv --epochs 5 --output_dir ./models/distilbert-finetuned

Dataset CSV format:
    text,label
    "This agreement is entered into...", Legal
    "Q3 revenue exceeded expectations...", Finance
    ...
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)

LABEL_LIST = ["Legal", "Finance", "Medical", "Technical", "News", "Other"]


class DocumentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    f1 = f1_score(labels, predictions, average="weighted")
    accuracy = (predictions == labels).mean()
    return {"f1": f1, "accuracy": accuracy}


def load_data(data_path: str):
    df = pd.read_csv(data_path)
    le = LabelEncoder()
    le.classes_ = np.array(LABEL_LIST)
    df["label_id"] = le.transform(df["label"])
    return df, le


def main(args):
    print(f"[1/5] Loading data from {args.data_path}...")
    df, le = load_data(args.data_path)

    train_df, val_df = train_test_split(df, test_size=0.15, stratify=df["label_id"], random_state=42)
    print(f"  Train: {len(train_df)} | Val: {len(val_df)}")
    print(f"  Classes: {LABEL_LIST}")

    print("[2/5] Loading DistilBERT tokenizer...")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    train_enc = tokenizer(list(train_df["text"]), truncation=True, padding=True, max_length=512)
    val_enc = tokenizer(list(val_df["text"]), truncation=True, padding=True, max_length=512)

    train_dataset = DocumentDataset(train_enc, list(train_df["label_id"]))
    val_dataset = DocumentDataset(val_enc, list(val_df["label_id"]))

    print("[3/5] Initializing DistilBERT for classification...")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(LABEL_LIST),
        id2label={i: l for i, l in enumerate(LABEL_LIST)},
        label2id={l: i for i, l in enumerate(LABEL_LIST)}
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        warmup_steps=200,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=2e-5,
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    print("[4/5] Training...")
    trainer.train()

    print("[5/5] Evaluating and saving model...")
    results = trainer.evaluate()
    print(f"\n✅ Final Results:\n  F1 Score: {results['eval_f1']:.4f}\n  Accuracy: {results['eval_accuracy']:.4f}")

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Save label mapping
    with open(os.path.join(args.output_dir, "label_map.json"), "w") as f:
        json.dump({"id2label": {i: l for i, l in enumerate(LABEL_LIST)}, "label_list": LABEL_LIST}, f, indent=2)

    print(f"\n✅ Model saved to: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for document classification")
    parser.add_argument("--data_path", type=str, default="./data/train.csv")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="./models/distilbert-finetuned")
    args = parser.parse_args()

    main(args)

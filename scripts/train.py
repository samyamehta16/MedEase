"""
scripts/train.py

Fine-tunes a Flan-T5 model on the MedEase medical summarization dataset.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/config.yaml --epochs 5
"""

import sys
import json
import argparse
from pathlib import Path

import yaml
import torch
import numpy as np
import pandas as pd
from loguru import logger
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def prepare_dataset(records: list[dict], tokenizer, max_source: int, max_target: int) -> Dataset:
    def preprocess(batch):
        source = [
            f"Summarize the following medical report:\n\n{t}"
            for t in batch["text"]
        ]
        model_inputs = tokenizer(
            source, max_length=max_source, truncation=True, padding="max_length"
        )
        labels = tokenizer(
            batch["summary"], max_length=max_target, truncation=True, padding="max_length"
        )
        model_inputs["labels"] = [
            [(tok if tok != tokenizer.pad_token_id else -100) for tok in label]
            for label in labels["input_ids"]
        ]
        return model_inputs

    df = pd.DataFrame(records)[["text", "summary"]].dropna()
    df = df[df["text"].str.strip().astype(bool) & df["summary"].str.strip().astype(bool)]
    hf_dataset = Dataset.from_pandas(df.reset_index(drop=True))
    return hf_dataset.map(preprocess, batched=True, remove_columns=hf_dataset.column_names)


# ---------------------------------------------------------------------------
# Evaluation compute function
# ---------------------------------------------------------------------------

def make_compute_metrics(tokenizer):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred

        # Replace -100 (padding) in labels
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        r1s, r2s, rLs = [], [], []
        for pred, ref in zip(decoded_preds, decoded_labels):
            s = scorer.score(ref.strip(), pred.strip())
            r1s.append(s["rouge1"].fmeasure)
            r2s.append(s["rouge2"].fmeasure)
            rLs.append(s["rougeL"].fmeasure)

        return {
            "rouge1": float(np.mean(r1s)),
            "rouge2": float(np.mean(r2s)),
            "rougeL": float(np.mean(rLs)),
        }

    return compute_metrics


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(cfg: dict, args):
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]

    processed_dir = Path(cfg["paths"]["data_processed"])
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    train_path = processed_dir / "train.json"
    val_path = processed_dir / "val.json"

    if not train_path.exists():
        logger.error(f"Training data not found at {train_path}. Run: python scripts/download_datasets.py")
        sys.exit(1)

    logger.info("Loading training data...")
    train_records = load_split(str(train_path))
    val_records = load_split(str(val_path))
    logger.info(f"Train: {len(train_records)} | Val: {len(val_records)}")

    # ------------------------------------------------------------------
    # Tokeniser and model
    # ------------------------------------------------------------------
    model_id = args.model_id or train_cfg["model_id"]
    logger.info(f"Loading model: {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

    max_src = args.max_source_length or train_cfg["max_source_length"]
    max_tgt = args.max_target_length or train_cfg["max_target_length"]

    # ------------------------------------------------------------------
    # Prepare HuggingFace datasets
    # ------------------------------------------------------------------
    logger.info("Tokenising datasets...")
    train_dataset = prepare_dataset(train_records, tokenizer, max_src, max_tgt)
    val_dataset = prepare_dataset(val_records, tokenizer, max_src, max_tgt)
    logger.info(f"Tokenised — train: {len(train_dataset)} | val: {len(val_dataset)}")

    # ------------------------------------------------------------------
    # Training arguments
    # ------------------------------------------------------------------
    use_fp16 = train_cfg.get("fp16", False) and torch.cuda.is_available()

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs or train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        warmup_steps=train_cfg["warmup_steps"],
        weight_decay=train_cfg["weight_decay"],
        logging_dir=str(output_dir / "logs"),
        logging_steps=train_cfg["logging_steps"],
        evaluation_strategy="steps",
        eval_steps=train_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=train_cfg["save_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        predict_with_generate=True,
        fp16=use_fp16,
        learning_rate=train_cfg["learning_rate"],
        report_to="none",
        save_total_limit=2,
        generation_max_length=max_tgt,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    logger.info("Starting training...")
    train_result = trainer.train()

    logger.info("Saving model...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Save training metrics
    metrics_path = output_dir / "train_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(train_result.metrics, f, indent=2)

    logger.info(f"\nTraining complete.")
    logger.info(f"Model saved to: {output_dir}")
    logger.info(f"Metrics: {train_result.metrics}")
    print("\nFinal training metrics:")
    for k, v in train_result.metrics.items():
        print(f"  {k}: {v}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Flan-T5 for medical summarization")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model_id", default=None, help="Override model ID from config")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--max_source_length", type=int, default=None)
    parser.add_argument("--max_target_length", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg, args)

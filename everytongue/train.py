"""Fine-tune an NLLB model on a parallel corpus.

Built for tiny datasets: dynamic padding, early stopping on a real held-out
validation set, and best-checkpoint restore — the guardrails that matter most
when you only have a few hundred sentence pairs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from everytongue.data import split_pairs
from everytongue.model import prepare_model_and_tokenizer

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "everytongue_config.json"


def train_translator(
    pairs: pd.DataFrame,
    src_code: str,
    tgt_code: str,
    output_dir: str | Path,
    base_model: str,
    similar_to: str = "spa_Latn",
    epochs: int = 30,
    learning_rate: float = 5e-5,
    batch_size: int = 4,
    max_length: int = 256,
    early_stopping_patience: int = 5,
    optim: str = "adafactor",
    seed: int = 42,
) -> dict:
    """Fine-tune ``base_model`` to translate src_code -> tgt_code.

    Returns a dict with the split sizes and final eval loss. The trained
    model, tokenizer, config, and the test split are saved to ``output_dir``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = split_pairs(pairs, seed=seed)
    # Persist the test split so `everytongue eval` scores data the model never saw.
    splits["test"].to_csv(output_dir / "test.csv", index=False)

    model, tokenizer = prepare_model_and_tokenizer(
        base_model, src_code, tgt_code, similar_to
    )
    tokenizer.src_lang = src_code
    tokenizer.tgt_lang = tgt_code

    def tokenize(batch):
        return tokenizer(
            batch["src"],
            text_target=batch["tgt"],
            truncation=True,
            max_length=max_length,
        )

    datasets = {
        name: Dataset.from_pandas(df, preserve_index=False).map(
            tokenize, batched=True, remove_columns=["src", "tgt"]
        )
        for name, df in splits.items()
    }

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        weight_decay=0.01,
        warmup_ratio=0.1,
        # Adafactor keeps optimizer memory near zero — the difference between
        # fitting on a laptop and OOMing. It's also the optimizer NLLB was
        # trained with.
        optim=optim,
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        report_to="none",
        seed=seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    logger.info("Training %s -> %s on %d pairs ...", src_code, tgt_code, len(splits["train"]))
    trainer.train()
    eval_metrics = trainer.evaluate()

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    config = {
        "src_code": src_code,
        "tgt_code": tgt_code,
        "base_model": base_model,
        "max_length": max_length,
        "train_pairs": len(splits["train"]),
        "val_pairs": len(splits["val"]),
        "test_pairs": len(splits["test"]),
        "eval_loss": eval_metrics.get("eval_loss"),
    }
    with open(output_dir / CONFIG_FILENAME, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    logger.info("Model saved to %s", output_dir)
    return config

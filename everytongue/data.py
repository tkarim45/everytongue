"""Load, clean, and split parallel sentence-pair data.

Accepts CSV, TSV, Excel, JSON, and JSONL files. The output is always a
DataFrame with two columns: ``src`` and ``tgt``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".jsonl"}

# Below this many cleaned pairs, results will likely be poor.
MIN_RECOMMENDED_PAIRS = 100


def load_pairs(
    path: str | Path,
    src_col: str | None = None,
    tgt_col: str | None = None,
) -> pd.DataFrame:
    """Load a parallel corpus into a DataFrame with columns [src, tgt].

    If ``src_col``/``tgt_col`` are omitted and the file has exactly two
    columns, the first is treated as source and the second as target.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".tsv":
        df = pd.read_csv(path, sep="\t")
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif ext == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:  # .json — list of {col: value} records
        with open(path, encoding="utf-8") as f:
            df = pd.DataFrame(json.load(f))

    if src_col is None and tgt_col is None:
        if len(df.columns) != 2:
            raise ValueError(
                f"File has {len(df.columns)} columns ({list(df.columns)}); "
                "pass --src-col and --tgt-col to pick the two to use."
            )
        src_col, tgt_col = df.columns[0], df.columns[1]
        logger.info("Auto-detected columns: src=%r tgt=%r", src_col, tgt_col)

    for col in (src_col, tgt_col):
        if col not in df.columns:
            raise ValueError(f"Column {col!r} not found. Available: {list(df.columns)}")

    out = df[[src_col, tgt_col]].copy()
    out.columns = ["src", "tgt"]
    return out


def clean_pairs(df: pd.DataFrame, max_words: int = 256) -> pd.DataFrame:
    """Strip whitespace, drop empties and duplicates, filter over-long rows."""
    n_start = len(df)
    df = df.copy()
    df["src"] = df["src"].astype(str).str.strip()
    df["tgt"] = df["tgt"].astype(str).str.strip()

    df = df[(df["src"] != "") & (df["tgt"] != "")]
    df = df[(df["src"].str.lower() != "nan") & (df["tgt"].str.lower() != "nan")]
    df = df.drop_duplicates()
    df = df[
        (df["src"].str.split().str.len() <= max_words)
        & (df["tgt"].str.split().str.len() <= max_words)
    ]
    df = df.reset_index(drop=True)

    logger.info("Cleaned data: %d pairs in, %d pairs out", n_start, len(df))
    if len(df) < MIN_RECOMMENDED_PAIRS:
        logger.warning(
            "Only %d pairs after cleaning. Expect rough results below ~%d; "
            "every additional pair helps a lot at this scale.",
            len(df),
            MIN_RECOMMENDED_PAIRS,
        )
    return df


def split_pairs(
    df: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Shuffle and split into train/val/test. Val and test get at least 8 rows
    each (when the data allows) so eval metrics aren't pure noise."""
    if len(df) < 20:
        raise ValueError(
            f"Need at least 20 pairs to train; got {len(df)}. "
            "Collect more data first — even 200 pairs makes a difference."
        )
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_val = max(8, int(n * val_frac))
    n_test = max(8, int(n * test_frac))

    test = df.iloc[:n_test]
    val = df.iloc[n_test : n_test + n_val]
    train = df.iloc[n_test + n_val :]
    logger.info("Split: train=%d val=%d test=%d", len(train), len(val), len(test))
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }

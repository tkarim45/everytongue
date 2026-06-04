import json

import pandas as pd
import pytest

from everytongue.data import clean_pairs, load_pairs, split_pairs


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "src": [f"source sentence {i}" for i in range(100)],
            "tgt": [f"target sentence {i}" for i in range(100)],
        }
    )


def test_load_pairs_csv(tmp_path):
    path = tmp_path / "pairs.csv"
    pd.DataFrame({"a": ["hola"], "b": ["hello"]}).to_csv(path, index=False)
    df = load_pairs(path)
    assert list(df.columns) == ["src", "tgt"]
    assert df.iloc[0]["src"] == "hola"


def test_load_pairs_json(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps([{"spanish": "hola", "qeqchi": "x"}]), encoding="utf-8")
    df = load_pairs(path, "spanish", "qeqchi")
    assert df.iloc[0]["tgt"] == "x"


def test_load_pairs_missing_column(tmp_path):
    path = tmp_path / "pairs.csv"
    pd.DataFrame({"a": ["x"], "b": ["y"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="not found"):
        load_pairs(path, "nope", "b")


def test_load_pairs_ambiguous_columns(tmp_path):
    path = tmp_path / "pairs.csv"
    pd.DataFrame({"a": ["x"], "b": ["y"], "c": ["z"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="columns"):
        load_pairs(path)


def test_clean_pairs_drops_duplicates_and_empties():
    df = pd.DataFrame(
        {
            "src": ["hola", "hola", "  ", "adios", "long " * 300],
            "tgt": ["x", "x", "y", "z", "w"],
        }
    )
    cleaned = clean_pairs(df)
    assert len(cleaned) == 2  # hola/x kept once, adios/z kept, empty+long dropped


def test_split_pairs_disjoint_and_complete(sample_df):
    splits = split_pairs(sample_df, seed=1)
    total = sum(len(s) for s in splits.values())
    assert total == len(sample_df)
    train_set = set(splits["train"]["src"])
    assert train_set.isdisjoint(set(splits["val"]["src"]))
    assert train_set.isdisjoint(set(splits["test"]["src"]))
    assert len(splits["val"]) >= 8
    assert len(splits["test"]) >= 8


def test_split_pairs_too_small():
    df = pd.DataFrame({"src": ["a"] * 10, "tgt": ["b"] * 10})
    with pytest.raises(ValueError, match="at least 20"):
        split_pairs(df)

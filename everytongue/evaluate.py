"""Evaluate a trained model with chrF++ and BLEU.

chrF++ is the headline metric: it works at the character level, which makes
it far more reliable than BLEU for morphologically rich and low-resource
languages where word-level n-gram overlap is sparse.
"""

from __future__ import annotations

import logging

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

from everytongue.translate import Translator

logger = logging.getLogger(__name__)


def evaluate_translator(
    translator: Translator,
    test_df: pd.DataFrame,
    num_samples: int = 5,
) -> dict:
    """Score the translator on a DataFrame with [src, tgt] columns."""
    sources = test_df["src"].tolist()
    references = test_df["tgt"].tolist()

    logger.info("Translating %d test sentences ...", len(sources))
    hypotheses = translator.translate(sources)

    chrf = CHRF(word_order=2)  # chrF++
    bleu = BLEU()
    chrf_score = chrf.corpus_score(hypotheses, [references]).score
    bleu_score = bleu.corpus_score(hypotheses, [references]).score

    samples = [
        {"source": s, "reference": r, "hypothesis": h}
        for s, r, h in list(zip(sources, references, hypotheses))[:num_samples]
    ]
    return {
        "chrf++": round(chrf_score, 2),
        "bleu": round(bleu_score, 2),
        "num_sentences": len(sources),
        "samples": samples,
    }

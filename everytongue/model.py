"""Model and tokenizer setup, including support for languages NLLB has
never seen.

NLLB-200 covers 200 languages, but most of the world's ~7000 don't make the
list. For those we register a brand-new language code as a special token and
initialize its embedding from the most similar language NLLB *does* know —
a well-established recipe for adapting NLLB to new languages.
"""

from __future__ import annotations

import logging

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "facebook/nllb-200-distilled-600M"


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lang_code_known(tokenizer, code: str) -> bool:
    """True if ``code`` already exists as a token in the tokenizer vocab."""
    return tokenizer.convert_tokens_to_ids(code) != tokenizer.unk_token_id


def add_new_language(model, tokenizer, code: str, similar_to: str) -> None:
    """Register a new language code and warm-start its embedding.

    The new code is added as a special token; the embedding matrix is resized
    and the new row is copied from ``similar_to`` so training starts from a
    linguistically sensible point instead of random noise.
    """
    if not lang_code_known(tokenizer, similar_to):
        raise ValueError(
            f"--similar-to language {similar_to!r} is not in the base model's "
            "vocabulary. Pick an NLLB-200 code, e.g. spa_Latn, eng_Latn, quy_Latn."
        )
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": list(tokenizer.additional_special_tokens)
            + [code]
        }
    )
    model.resize_token_embeddings(len(tokenizer))

    new_id = tokenizer.convert_tokens_to_ids(code)
    sim_id = tokenizer.convert_tokens_to_ids(similar_to)
    embeddings = model.get_input_embeddings()
    with torch.no_grad():
        embeddings.weight[new_id] = embeddings.weight[sim_id].clone()
    logger.info(
        "Added new language %r (token id %d), embedding initialized from %r",
        code,
        new_id,
        similar_to,
    )


def prepare_model_and_tokenizer(
    base_model: str,
    src_code: str,
    tgt_code: str,
    similar_to: str = "spa_Latn",
):
    """Load base model + tokenizer, registering any unknown language codes."""
    logger.info("Loading base model %s ...", base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model)

    for code in (src_code, tgt_code):
        if not lang_code_known(tokenizer, code):
            add_new_language(model, tokenizer, code, similar_to)

    return model, tokenizer

"""Inference: load a trained EveryTongue model directory and translate text."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

logger = logging.getLogger(__name__)


class Translator:
    """Loads a model directory produced by ``everytongue train`` and translates.

    >>> t = Translator("./models/spa-kek")
    >>> t.translate(["Hay una araña en la cabeza del niño"])
    ["Wan jun aj am sa' xjolom li ch'ina'al"]
    """

    def __init__(self, model_dir: str | Path, device: str | None = None):
        from everytongue.model import best_device
        from everytongue.train import CONFIG_FILENAME

        model_dir = Path(model_dir)
        config_path = model_dir / CONFIG_FILENAME
        if not config_path.exists():
            raise FileNotFoundError(
                f"No {CONFIG_FILENAME} in {model_dir} — is this a directory "
                "produced by `everytongue train`?"
            )
        with open(config_path, encoding="utf-8") as f:
            self.config = json.load(f)

        self.device = device or best_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device)
        self.model.eval()

        self.tokenizer.src_lang = self.config["src_code"]
        self._forced_bos = self.tokenizer.convert_tokens_to_ids(self.config["tgt_code"])
        logger.info(
            "Loaded %s -> %s model on %s",
            self.config["src_code"],
            self.config["tgt_code"],
            self.device,
        )

    def translate(
        self,
        texts: list[str] | str,
        num_beams: int = 5,
        max_length: int | None = None,
        batch_size: int = 16,
    ) -> list[str]:
        """Translate a string or list of strings. Always returns a list."""
        if isinstance(texts, str):
            texts = [texts]
        max_length = max_length or self.config.get("max_length", 256)

        results: list[str] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self.device)
            with torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    forced_bos_token_id=self._forced_bos,
                    num_beams=num_beams,
                    max_length=max_length,
                    no_repeat_ngram_size=3,
                )
            results.extend(
                self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            )
        return results

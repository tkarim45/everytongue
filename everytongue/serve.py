"""Local web UI for a trained model (requires `pip install everytongue[serve]`)."""

from __future__ import annotations

import logging
from pathlib import Path

from everytongue.translate import Translator

logger = logging.getLogger(__name__)


def serve(model_dir: str | Path, port: int = 7860, share: bool = False) -> None:
    try:
        import gradio as gr
    except ImportError as e:
        raise SystemExit(
            "gradio is not installed. Run: pip install 'everytongue[serve]'"
        ) from e

    translator = Translator(model_dir)
    src = translator.config["src_code"]
    tgt = translator.config["tgt_code"]

    def do_translate(text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        # Translate line by line so multi-line input behaves sensibly.
        lines = [line for line in text.splitlines() if line.strip()]
        return "\n".join(translator.translate(lines))

    demo = gr.Interface(
        fn=do_translate,
        inputs=gr.Textbox(lines=4, label=f"Text ({src})"),
        outputs=gr.Textbox(lines=4, label=f"Translation ({tgt})"),
        title=f"EveryTongue Translator — {src} → {tgt}",
        description=(
            "Trained with [EveryTongue](https://github.com/tkarim45/everytongue) — "
            "a translator for any language from a spreadsheet."
        ),
        allow_flagging="never",
    )
    demo.launch(server_port=port, share=share)

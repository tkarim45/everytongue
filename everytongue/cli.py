"""EveryTongue command-line interface.

    everytongue train     --data pairs.xlsx --src-code spa_Latn --tgt-code kek_Latn
    everytongue translate --model ./models/spa-kek --text "Hola"
    everytongue eval      --model ./models/spa-kek
    everytongue serve     --model ./models/spa-kek
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from everytongue.model import DEFAULT_BASE_MODEL


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_train(args: argparse.Namespace) -> None:
    from everytongue.data import clean_pairs, load_pairs
    from everytongue.evaluate import evaluate_translator
    from everytongue.train import train_translator
    from everytongue.translate import Translator

    pairs = clean_pairs(
        load_pairs(args.data, args.src_col, args.tgt_col), max_words=args.max_words
    )
    output_dir = Path(
        args.output or f"./models/{args.src_code.split('_')[0]}-{args.tgt_code.split('_')[0]}"
    )

    config = train_translator(
        pairs,
        src_code=args.src_code,
        tgt_code=args.tgt_code,
        output_dir=output_dir,
        base_model=args.base_model,
        similar_to=args.similar_to,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        optim=args.optim,
        seed=args.seed,
    )
    print(f"\nTraining complete. Model saved to: {output_dir}")
    print(json.dumps(config, indent=2, ensure_ascii=False))

    print("\nScoring on held-out test set ...")
    import pandas as pd

    test_df = pd.read_csv(output_dir / "test.csv")
    metrics = evaluate_translator(Translator(output_dir), test_df)
    _print_metrics(metrics)
    print(f"\nTry it:  everytongue serve --model {output_dir}")


def cmd_translate(args: argparse.Namespace) -> None:
    from everytongue.translate import Translator

    translator = Translator(args.model)
    if args.text:
        texts = [args.text]
    elif args.file:
        texts = [
            line.strip()
            for line in Path(args.file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        texts = [line.strip() for line in sys.stdin if line.strip()]

    for translation in translator.translate(texts, num_beams=args.beams):
        print(translation)


def cmd_eval(args: argparse.Namespace) -> None:
    from everytongue.data import clean_pairs, load_pairs
    from everytongue.evaluate import evaluate_translator
    from everytongue.translate import Translator

    model_dir = Path(args.model)
    if args.data:
        test_df = clean_pairs(load_pairs(args.data, args.src_col, args.tgt_col))
    else:
        test_path = model_dir / "test.csv"
        if not test_path.exists():
            raise SystemExit(
                f"No test.csv found in {model_dir} and no --data given."
            )
        import pandas as pd

        test_df = pd.read_csv(test_path)

    metrics = evaluate_translator(Translator(model_dir), test_df)
    _print_metrics(metrics)


def cmd_serve(args: argparse.Namespace) -> None:
    from everytongue.serve import serve

    serve(args.model, port=args.port, share=args.share)


def _print_metrics(metrics: dict) -> None:
    print(f"\nchrF++: {metrics['chrf++']}    BLEU: {metrics['bleu']}    "
          f"({metrics['num_sentences']} sentences)")
    print("\nSample translations:")
    for s in metrics["samples"]:
        print(f"  src: {s['source']}")
        print(f"  ref: {s['reference']}")
        print(f"  hyp: {s['hypothesis']}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="everytongue",
        description="Train a neural translator for any language from a spreadsheet.",
    )
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p = sub.add_parser("train", help="fine-tune a translator on sentence pairs")
    p.add_argument("--data", required=True, help="CSV/TSV/XLSX/JSON/JSONL of sentence pairs")
    p.add_argument("--src-col", help="source column name (auto-detected for 2-column files)")
    p.add_argument("--tgt-col", help="target column name (auto-detected for 2-column files)")
    p.add_argument("--src-code", required=True,
                   help="source language code, e.g. spa_Latn (NLLB code, or invent one)")
    p.add_argument("--tgt-code", required=True,
                   help="target language code, e.g. kek_Latn (NLLB code, or invent one)")
    p.add_argument("--similar-to", default="spa_Latn",
                   help="for languages NLLB doesn't know: the closest NLLB language "
                        "(used to warm-start the new language embedding)")
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--output", help="output dir (default ./models/<src>-<tgt>)")
    p.add_argument("--epochs", type=int, default=30, help="max epochs; early stopping applies")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-words", type=int, default=256, help="drop pairs longer than this")
    p.add_argument("--optim", default="adafactor",
                   help="optimizer (adafactor = low memory, fits on laptops; or adamw_torch)")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_train)

    # translate
    p = sub.add_parser("translate", help="translate text with a trained model")
    p.add_argument("--model", required=True, help="model directory from `everytongue train`")
    p.add_argument("--text", help="a single sentence to translate")
    p.add_argument("--file", help="file with one sentence per line")
    p.add_argument("--beams", type=int, default=5)
    p.set_defaults(func=cmd_translate)

    # eval
    p = sub.add_parser("eval", help="score a model with chrF++ and BLEU")
    p.add_argument("--model", required=True)
    p.add_argument("--data", help="eval file (default: the held-out test.csv saved at training)")
    p.add_argument("--src-col")
    p.add_argument("--tgt-col")
    p.set_defaults(func=cmd_eval)

    # serve
    p = sub.add_parser("serve", help="launch a local web UI")
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public gradio link")
    p.set_defaults(func=cmd_serve)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    _setup_logging(args.verbose)
    args.func(args)


if __name__ == "__main__":
    main()

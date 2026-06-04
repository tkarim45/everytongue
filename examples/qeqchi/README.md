# Q'eqchi' ↔ Spanish

Q'eqchi' (ISO 639-3: `kek`) is a Mayan language with ~800,000 speakers in
Guatemala and Belize. It has no support in Google Translate or NLLB-200.

`pairs.json` contains ~2,000 raw Spanish ↔ Q'eqchi' sentence pairs
(~660 unique after deduplication).

## Train Spanish → Q'eqchi'

```bash
everytongue train --data examples/qeqchi/pairs.json \
  --src-col spanish --tgt-col qeqchi \
  --src-code spa_Latn --tgt-code kek_Latn \
  --similar-to spa_Latn \
  --output ./models/spa-kek
```

## Train Q'eqchi' → Spanish

```bash
everytongue train --data examples/qeqchi/pairs.json \
  --src-col qeqchi --tgt-col spanish \
  --src-code kek_Latn --tgt-code spa_Latn \
  --similar-to spa_Latn \
  --output ./models/kek-spa
```

## Try it

```bash
everytongue translate --model ./models/spa-kek --text "Hay una araña en la cabeza del niño"
everytongue serve --model ./models/spa-kek
```

Notes:

- `kek_Latn` is not an NLLB code — EveryTongue registers it as a new language and
  warm-starts its embedding from Spanish (`--similar-to spa_Latn`), the
  dominant contact language.
- With only ~660 pairs, expect word- and phrase-level competence rather than
  fluent long-form translation. More data is the single biggest lever.

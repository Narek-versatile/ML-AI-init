# ML-AI-init

Building a language model from scratch, in public, one derivation at a time.

No ML background going in — everything here, including the math (backprop by hand,
attention, cross-entropy), is derived rather than imported from a tutorial. See
[ROADMAP.md](ROADMAP.md) for the full phase plan and progress log.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate   # Windows
pip install -r requirements.txt
```

## Layout

```
src/          source code
data/         corpora and generated artifacts (vocab.json etc. are gitignored)
ROADMAP.md    phase plan + progress log
```

## Status

Phase 0/1 — character tokenizer built and tested ([src/helpers/coders.py](src/helpers/coders.py)).
Next: tensor batching and a bigram baseline model.

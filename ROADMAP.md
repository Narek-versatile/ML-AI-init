# Build a Language Model From Scratch

**Mode:** Socratic. Narek writes the code. Claude asks questions, reviews, and only
drops to "here's the spec" when genuinely stuck.
**Math:** derived properly, not black-boxed.
**Hardware:** i7-1365U / 15GB RAM / Intel Iris Xe (no CUDA). Phases 0-2 run locally on CPU.
Phase 3+ moves to a free cloud GPU (Colab / Kaggle).

---

## Phase 0 — Foundations (~1 week)

- [ ] Python venv + PyTorch (CPU build) + numpy + matplotlib
- [ ] Tensors: shape, broadcasting, `@` vs `*`, reshaping, indexing
- [ ] Derivatives by hand: chain rule on a scalar, then on a matrix
- [ ] Build a 2-layer neural net on toy data with **no autograd** — you compute
      the gradients yourself
- [ ] Rebuild the same net with autograd, confirm gradients match to ~1e-6

**Done when:** you can explain why `loss.backward()` is not magic.

## Phase 1 — The simplest possible language model (~1 week)

- [ ] Character tokenizer (encode/decode), train/val split
- [ ] Batching: what a `(B, T)` tensor of token ids means
- [ ] Bigram model — literally one lookup table
- [ ] Derive cross-entropy loss; understand why loss ≈ ln(vocab_size) at init
- [ ] Training loop; sampling loop

**Done when:** it emits gibberish with correct letter statistics. Val loss ≈ 2.5 on tiny Shakespeare.

## Phase 2 — Attention and the Transformer (~2-3 weeks) ← the real content

- [ ] The motivating problem: tokens can't see each other. Fix it with averaging.
- [ ] Averaging as matrix multiply with a lower-triangular mask
- [ ] Make the weights *learned* → derive Query/Key/Value
- [ ] Why divide by √d_k (derive the variance argument)
- [ ] Multi-head attention
- [ ] LayerNorm — derive its backward pass
- [ ] Residual connections — why they make deep nets trainable
- [ ] The feed-forward block; why 4x expansion
- [ ] Positional embeddings
- [ ] Assemble: a real GPT, ~10M params

**Done when:** val loss ≈ 1.5 on Shakespeare and the output is recognizably English-shaped.

## Phase 3 — Making it real (~2 weeks)

- [ ] Implement BPE tokenization yourself
- [ ] Move to Colab/Kaggle GPU; mixed precision; checkpointing
- [ ] Loss curves, eval harness, hyperparameter sweeps
- [ ] Sampling: temperature, top-k, top-p — and what each actually does to the distribution
- [ ] Scaling laws: params vs. data vs. compute

**Done when:** you've trained on ~100MB+ of real text on a GPU and can defend your hyperparameters.

## Phase 4 — Your actual chatbot (~2-3 weeks)

> **Reality check, decided up front:** a model you pretrain yourself will *not*
> know facts about your topic. Factual knowledge takes billions of tokens and
> real money. The from-scratch model is how you *understand* the machine. The
> working chatbot gets built a different way — and by then you'll understand
> every layer inside it.

- [ ] Pick the topic + gather the corpus
- [ ] Track A: LoRA fine-tune a small open model (0.5B–3B class) on your data
- [ ] Track B: RAG — embeddings, chunking, vector search, retrieval + prompt assembly
- [ ] Evaluate: does it actually answer correctly? Build a test set.

**Done when:** it answers questions about your topic and cites its sources.

## Phase 5 — Ship (~1 week)

- [ ] CLI or web UI
- [ ] README with architecture diagram, loss curves, honest limitations
- [ ] Public GitHub repo + a writeup of what you learned

---

## Log

| Date | Phase | What happened |
|------|-------|---------------|
| 2026-08-06 | 0 | Project scoped. |

# sae-under-quantization

**Does a sparse autoencoder trained on fp16 activations still describe a
quantized model's residual stream?**

Sparse autoencoders are increasingly used as deployment-time interpretability
and steering tools for LLMs. In deployment those LLMs are almost always
quantized (int8 / nf4 / int4 GPTQ / AWQ / …). The SAE itself is typically
trained on full-precision (fp16 / bf16) activations. Whether a fp16-trained
dictionary transfers to the quantized model has not been publicly
characterized at the sub-1B-model scale.

**Headline finding on Qwen2.5-0.5B layer 9, with a TopK SAE (k = 32, 16×
expansion, 14 336 features) trained on 10 M fp16 OpenWebText activations:**

| precision | stable (r > 0.9 vs fp16) | drifted (0.5 < r ≤ 0.9) | died (r ≤ 0.5) | median r | CE recovered |
|-----------|--------------------------|-------------------------|-----------------|----------|---------------|
| **int8**  | **7 482 / 7 485 (99.96 %)** | 3                  | **0**           | 0.991    | 0.982         |
| **nf4**   | **6 539 / 7 485 (87.4 %)**  | 946 (12.6 %)       | **0**           | 0.961    | 0.982         |

- **Zero features die** at either precision.
- The minimum activation correlation across *all* 7 485 fp16-active
  features under nf4 is **r = 0.618**.
- CE recovery via splice intervention is invariant across precisions
  (0.9815 fp16, 0.9816 int8, 0.9817 nf4) — both the clean baseline and the
  SAE-spliced baseline degrade in lockstep, so the *fraction of next-token
  signal preserved by the SAE* stays constant.

**One-line claim:** A fp16-trained SAE feature dictionary transfers
losslessly (int8) or near-losslessly (nf4) to bitsandbytes-quantized
versions of Qwen2.5-0.5B. SAE-based interpretability tools developed against
full-precision weights transfer directly to deployment-grade quantization at
this scale.

## Setup

- **Base model**: [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- **SAE checkpoint**: [`legible-weights/sae-qwen2.5-0.5b-l9`](https://huggingface.co/legible-weights/sae-qwen2.5-0.5b-l9)
  v0.2 (CE recovered 0.98 on fp16, 6 dead features, well-characterized)
- **Quantization** via [bitsandbytes](https://github.com/TimDettmers/bitsandbytes):
  `load_in_8bit=True` and `load_in_4bit=True` with `bnb_4bit_quant_type='nf4'`
- **Eval data**: 50 000 layer-9 activations + 8 CE-recovery batches from a
  held-out slice of FineWeb-Edu, *same texts* through all three precisions

## Full writeup

See [NOTES.md](NOTES.md) — methodology, results, prior-art positioning,
limitations, and follow-ups.

## Reproducing

```bash
pip install torch>=2.3 transformers>=4.40 huggingface_hub>=0.23 \
            datasets>=2.19 numpy>=1.26 tqdm>=4.66 \
            bitsandbytes>=0.43 safetensors

# Download the v0.2 SAE from HF (we use it unchanged as the reference dict)
huggingface-cli download legible-weights/sae-qwen2.5-0.5b-l9 \
    v0.2/sae.safetensors v0.2/config.json v0.2/sae.pt \
    --local-dir checkpoints/sae-qwen2.5-0.5b-l9

# Run the three-precision experiment (~5 min on a 4090)
PYTHONPATH=src python run_experiment.py \
    --sae checkpoints/sae-qwen2.5-0.5b-l9/v0.2 \
    --n-tokens 50000 --seq-len 256 --n-ce-batches 8 \
    --out results
```

Outputs land in `results/`: `report.json` (headline metrics),
`per_feature_corr_{int8,nf4}.npy` (per-feature Pearson correlation vs fp16,
shape (14 336,)), and `feature_active_mask_{int8,nf4}.npy` (boolean masks).

## Prior art (verified gap)

- LessWrong, ["Monosemanticity and Quantization"](https://www.lesswrong.com/posts/8uMA6vwitdwqs5AH4/monosemanticity-and-quantization)
  — flags this as unexplored.
- [arxiv:2504.04215](https://arxiv.org/html/2504.04215v1) — studies *safety
  circuits* under compression, not SAE features or activation correlation.
- No public artifact at sub-1B model scale; no published metric of "X % of
  features retain r > T at K bits".

## What's NOT in v0.1

- One model, one layer (Qwen2.5-0.5B, L9). Other depths and architectures
  could behave differently.
- Two precisions below fp16: int8 and nf4 via bitsandbytes. GPTQ / AWQ /
  SmoothQuant (calibration-based) might preserve features better; int2 /
  ternary / BitNet-1.58 would stress the dictionary harder and is the
  natural follow-up.
- No per-feature taxonomy (which *kinds* of features drift most under
  nf4 — morphological? semantic? rare-firing?).
- No causal validation (firing-pattern transferability, not yet ablation-
  effect transferability).

## Part of

[legible-weights](https://github.com/legibleweights/legible-weights) — an
umbrella research thread on interpretability of small open-weight LLMs.

## License

MIT.

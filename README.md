# Attention-sensitivity evaluation

A runnable, synthetic-only demonstration of grouped-query attention (GQA)
sensitivity. **Source available for local noncommercial evaluation, not OSI open
source.**

For a key coordinate shared by several query heads, the projected derivative
contributions must be summed before squaring. This small module extracts the
original attention reference and sensitivity computation from an independent
research archive, with no model/checkpoint dependencies.

## Run
Python 3.10+ and PyTorch, installed separately:

    python -m unittest discover -s tests -v

Tests use seeded random tensors, one CPU thread, and PyTorch automatic
differentiation as an independent numerical check. No downloads or model execution.
The preserved configuration uses 2 KV heads, 14 query heads, head dimension 64,
and output dimension 896. This is not a general-purpose attention library.

## What this does not establish
This is a Jacobian/salience demonstration, **not a working compression deployment**.
It includes neither the quantizer nor the full model harness. It makes no
language-quality, throughput, GPU, or SOTA claim. The larger historical experiment
used synthetic token IDs; its strict quality gate accepted zero compressed layers,
so that gate fell back to uncompressed FP32 (1.000x compression).
Correct local derivatives do not establish useful end-to-end model quality.
Cross-coordinate/token terms are omitted by this diagonal salience approximation.

## Rights
See LICENSE, NOTICE.md and PROVENANCE.json. Hosting-platform terms may independently
grant rights that this license does not revoke.

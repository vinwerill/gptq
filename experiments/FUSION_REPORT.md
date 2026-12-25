# Per-column GPTQ fusion experiment

Completed on RTX 4050 Laptop, Python 3.10, torch 2.5.1+cu124, Triton 3.1.0.
Original gptq.py and opt.py are unchanged; experiment injects a class in memory.

## Fused work

One Triton program owns 8 complete output rows and handles one column step.
It loads the current weight, scale, zero and Hessian diagonal, computes round-to-
nearest-even/clamp/dequantization, Q, normalized error and diagnostic loss, then
updates all remaining columns in its owned rows. Q/Err/Loss are written once.
Different programs own disjoint rows; column dependencies remain ordered by the
CUDA stream. Column index is runtime, avoiding specialization for every column.
Multiplication contraction is disabled; division uses div_rn.

Scope is FP32 working matrices, 4-bit asymmetric per-channel quantization (maxq
hardcoded 15), contiguous per-row scale/zero and contiguous Q/E/L buffers.
W and H use explicit strides; both H strides are required because Cholesky may
return column-major tensors. Not a general replacement for all GPTQ modes.
Group parameter calculation and block-external GEMM are unchanged. Diagnostic
loss is retained. No multi-column persistent/shared-memory algorithm implemented.

The first implementation incorrectly assumed H stride(1)=1. Full-model Cholesky
validation failed downstream. This was fixed by passing both H strides; synthetic
validation was extended to column-major/strided H. Failed run was excluded.

## Correctness

Sequential full-block tests: 37x32 (masked rows), 768x128, 3072x128, column-major
strided H. W, Q, normalized error and diagnostic loss all matched exactly (max
absolute error zero). Earlier row-major tests also passed before the stride fix.

Full model: facebook/opt-125m, 4-bit, blocksize=128, groupsize=128, four 128-token
handwritten calibration samples, seed=0, TF32 disabled. Evaluation uses the same
short handwritten repetitive text as previous experiments, not a quality benchmark.
All nine full-model runs, including warmups, matched the original baseline's
Transformer layer weight tensors exactly: zero changed elements, max error zero.
Evaluation loss was 0.80615234375. This is tested-case equivalence, not a proof for
other inputs, modes or devices.

## Full sequential quantization wall time

Warm each of three variants once, then two measured rounds in reverse order.
Timing is the same opt_sequential wall interval as earlier experiments: includes
calibration layer forwards, CPU/GPU layer transfers and original synchronizations;
excludes model loading, baseline evaluation and post-quantization evaluation.

|variant|two measured times (s)|mean (s)|
|---|---|---|
|original PyTorch|38.300,40.445|39.372|
|rank-1 multiply/subtract fusion only|40.833,37.784|39.309|
|per-column quantize/error/loss/update fusion|6.008,5.281|5.644|

Per-column fusion: about 6.98x speedup / 85.7% lower quantization time.
Two repeats are exploratory; clocks/thermals were not controlled. Large observed
gap is much greater than previous small tile-only fluctuations, but more repeats
and representative calibration are needed before generalizing.

Interpretation: per-column fusion eliminates multiple eager elementwise launches,
intermediates, and the per-column quantize() Python branch on CUDA maxq. That
branch may cause host/device synchronization. No ablation or timeline was done to
separate those effects, so do not attribute all speedup to memory bandwidth or
fusion alone. Remaining group parameter updates and outer GEMM still use PyTorch.
This speeds quantization, not packed INT4 model inference.

## Reproduce

```bash
cd /mnt/c/gptq
PYTHONPATH=.:experiments HF_HOME=/mnt/c/gptq/.hf-cache HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/mnt/c/gptq/.triton-cache .env-gptq/bin/python -u experiments/fusion_experiment.py
```

Artifacts: column_fusion.py, fusion_experiment.py, fusion_results.json, fusion.log.
A separate fusion_debug.py/log was used for nonfinite diagnostics and is not a
performance or paired weight-equivalence result. Official results are in
fusion_results.json from the final successful run.

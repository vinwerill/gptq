# Rank-1 fusion, memory layout and tile experiment

Hardware: RTX 4050 Laptop. torch 2.5.1+cu124, Triton 3.1.0.
Production gptq.py is unchanged. Experimental variants are compiled in memory.

Kernel: W[row,col] -= err[row] * h[col]. FP32, contraction disabled.
One-dimensional tiles contain 256 or 1024 elements; coalesced mapping assigns
adjacent lanes to adjacent columns. Strided control assigns adjacent lanes to
rows. No shared-memory multi-column algorithm or Tensor Core tiling implemented.

Microbenchmark: synthetic FP32 W with row-major shape [768 or 3072,128], strided
err vector matching actual GPTQ usage. start=0,64,127. One-update correctness
compared against PyTorch; maximum absolute error was zero in every tested case.
Five warmups then five batches of 100 in-place updates; report median per update.
CUDA-event timings include launch starvation/host gaps; these are eager-path
latencies, not isolated GPU kernel durations. Order fixed, not randomized.

|rows|remaining columns|PyTorch us|strided256 us|coalesced256 us|coalesced1024 us|
|---|---|---|---|---|---|
|768|128|37.29|20.98|52.64|15.98|
|768|64|28.96|16.17|15.68|17.35|
|768|1|30.40|16.41|15.84|18.35|
|3072|128|73.83|350.18|27.78|16.36|
|3072|64|31.79|31.42|16.24|16.83|
|3072|1|28.88|16.36|16.49|18.72|

Coalesced1024 selected by minimum summed microbenchmark latency among the two
coalesced variants. Some individual cases favor 256; tile size is shape-dependent.
Large strided case illustrates layout sensitivity, without proving bandwidth
bottleneck from hardware counters. Fusion and layout effects cannot be isolated
from PyTorch comparison alone; strided vs coalesced controls help separate them.

Full OPT-125M: original four handwritten calibration texts, 128 tokens, 4-bit,
groupsize=128, blocksize=128, seed=0, TF32 disabled. Same short evaluation text.
Warmup each variant once, then two measured pairs (PyTorch followed by Triton).

|variant|measured seconds|mean seconds|evaluation loss|
|---|---|---|---|
|PyTorch|37.417,40.008|38.712|0.80615234375|
|coalesced1024|37.068,36.310|36.689|0.80615234375|

Mean time reduction 5.23%, speedup 1.055x. Pairwise reductions approximately
0.93% and 9.24% show substantial noise: two repeats and fixed order do not
establish a robust speedup. GPU clocks/temperature were not controlled.
Quantized Transformer layer weight tensors compared to paired PyTorch baseline:
zero different elements and max absolute error zero, including warmup comparison.
This is not a general numerical equivalence guarantee or formal quality benchmark.
First Triton full-model run took 155.05 seconds including shape specialization
compilation; excluded from steady-state timing, retained in raw JSON.

Conclusion: coalescing and fusion help this update in tested microbenchmarks;
full GPTQ benefit is modest/uncertain because quantization, other elementwise
kernels and Python launches remain. Next step would fuse more of the per-column
work and validate across more shapes/repetitions, rather than assume shared
memory tiling alone will improve end-to-end performance.

Reproduce in WSL:

```bash
cd /mnt/c/gptq
PYTHONPATH=.:experiments HF_HOME=/mnt/c/gptq/.hf-cache HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/mnt/c/gptq/.triton-cache .env-gptq/bin/python -u experiments/rank1_experiment.py
```

Artifacts: rank1_kernels.py, rank1_experiment.py, rank1_results.json, rank1.log.
Existing result.json and previous experiments were not overwritten.

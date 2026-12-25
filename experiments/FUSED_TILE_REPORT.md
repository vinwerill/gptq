# Fused GPTQ tiling and memory-layout experiment

Completed on RTX 4050 Laptop, torch 2.5.1+cu124, Triton 3.1.0.
Original production GPTQ and previous column_fusion.py are unchanged.
New experimental kernel: fused_tiled_kernel.py.

## Scope

Each program owns R complete output rows, quantizes one column, computes error
and diagnostic loss, and updates remaining columns. This remains ONE column per
launch, not persistent multi-column/shared-memory tiling. R=1,2,4,8,16,32;
warps=1,2,4,8 for R<=4 and 4,8 otherwise. Two output sizes (768/3072) and two
physical W layouts (row-major/column-major): 72 cases.
Q, error and loss buffers stay contiguous row-major in both layouts.
W and H access use both tensor strides. FP32, 4-bit asymmetric per-channel only.
No contraction; round-to-nearest-even division/rounding.

The initial R=1/warps=8 test exposed an in-program synchronization hazard:
weights and Q matched but intermediate error/loss differed. Added a program-wide
barrier before weight updates; all 72 configurations then matched W/Q/error/loss
exactly after 128 sequential columns. Failed attempt excluded from results.
ALL final configurations, including baseline R=8/warps=4, use this barrier.
Thus full-model baseline here is the barrier-enabled 8/4 kernel, not a fresh
measurement of the previous barrier-free column_fusion.py.

Layouts explore the tradeoff between strided current-column reads and contiguous
remaining-column updates. Compiler-selected lane layout was not inspected and no
memory-transaction counters collected: this is a layout/coalescing experiment,
not a measurement proving specific transactions or bandwidth saturation.

## Profiling

Compile, correctness check and warmup precede capture. A graph contains all 128
column updates for one block, no host work between those captured updates.
Each graph is warmed three times. Five measured rounds, randomized configuration
and eager/graph order; keep all five values and report medians.
Eager timing includes Python dispatch gaps. Repeated updates use hot W data and
can converge onto quantized values; data-dependent control flow is unchanged.
Graph microbenchmarks exclude conversion into column-major storage.
Selection uses minimum graph median, with no independent microbenchmark holdout.
GPU clocks/thermals and Windows/WSL scheduling were not controlled.

## Graph milliseconds for a complete 128-column block

|rows|row-major 8/4|column-major 8/4|best row-major R/warps (ms)|best column-major R/warps (ms)|
|---|---|---|---|---|
|768|0.4198|0.4905|8/4 (0.4198)|32/4 (0.3909)|
|3072|0.9370|1.0270|16/4 (0.8632)|32/4 (0.6134)|

Changing layout alone at fixed 8/4 was slower. Changing row tile helps selected
Graph cases, especially column-major 32/4 for 3072 rows, but does not establish an
end-to-end benefit. Best 3072 row-major eager time was 4.056 ms vs baseline
2.855 ms despite better graph time: GPU microselection can disagree with eager
path performance. Raw eager values and all parameters are in JSON.

## Complete OPT-125M quantization

4-bit, blocksize/groupsize 128, four 128-token handwritten calibration sequences,
seed=0, TF32 off, same previous evaluation text. One warmup each then two rounds,
second reversed. Times include layer transfers, layer forwards, group updates,
outer GEMM, and (column-major case) converting each W1 block into that layout.

|variant|measured seconds|mean seconds|
|---|---|---|
|fixed fused R=8, warps=4, row-major|6.295,6.098|6.197|
|row-major: R=8 for 768, R=16 for 3072, warps=4|9.305,6.861|8.083|
|column-major R=32, warps=4|6.694,6.975|6.834|

Column-major is about 10.3% slower than fixed fused baseline. Tuned row mean is
about 30.4% slower, with large run-to-run variability. Two repeats do not establish
statistical significance. No new end-to-end acceleration was demonstrated.
Every full-model run including warmups matched baseline Transformer weight
 tensors exactly (0 changed elements, max error 0); evaluation loss 0.80615234375.
Tiny handwritten evaluation checks functionality, not general model quality.

Conclusion: retain existing fused row-major 8/4 for this workload. Layout and
row tiling affect kernel timing, but favorable Graph results did not survive the
full eager GPTQ path. Conversion, dispatch and other operations can offset gains;
this experiment does not isolate their exact shares. Next useful direction is
reducing per-column launches with persistent/multi-column fusion or graphing a
larger valid quantization segment, rather than blindly changing layout.

## Reproduction

```bash
cd /mnt/c/gptq
PYTHONPATH=.:experiments HF_HOME=/mnt/c/gptq/.hf-cache HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/mnt/c/gptq/.triton-cache .env-gptq/bin/python -u experiments/fused_tile_sweep.py
```

Artifacts: fused_tiled_kernel.py, fused_tile_sweep.py, fused_tile_results.json,
fused_tile.log. Earlier results were preserved.

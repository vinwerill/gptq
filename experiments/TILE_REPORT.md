# Tile/warp tuning and revised profiling

Completed on RTX 4050 Laptop, torch 2.5.1+cu124, Triton 3.1.0.

Sweep: output rows 768/3072, remaining columns 1/8/32/64/96/128.
Tiles 128/256/512 use warps 1/2/4/8; tiles 1024/2048 use warps 4/8.
16 configurations per shape, plus PyTorch: 204 shape/configuration cases.
Every case passed exact equality against the same-input PyTorch update.
Production gptq.py is unchanged. rank1_kernels.update now accepts num_warps
with default 4; previous experiment calls remain compatible.

## Revised profiling

- Compile and warm each specialization before timing.
- Warm on a side stream with explicit stream dependencies before CUDA Graph capture.
- Capture 100 sequential in-place updates in each graph. Divide graph event time
  by 100; graph construction and compilation are excluded.
- Separately time 100 ordinary eager calls using CUDA events. This includes host
  launch starvation; graph timing largely removes per-update Python gaps.
- Five rounds with randomized configuration order and graph/eager mode order.
  Raw five samples and medians are retained, rather than only a single best time.
- Warm each full-model variant, then measure two rounds in opposite orders.

Graphs repeatedly update the same cached W in place, with synthetic strided err.
These timings represent a hot-data update chain, not independent kernels with
cold inputs or the entire GPTQ column loop. GPU clock, thermals and Windows/WSL
scheduling were not controlled; graph timing still fluctuated. No hardware
performance counters were collected. Tuning winners are exploratory, selected
from these same five samples; no independent microbenchmark confirmation set.

## CUDA Graph results (microseconds per update)

|rows|remaining|PyTorch|fixed 1024/4|selected tile/warps|selected time|
|---|---|---|---|---|---|
|768|1|19.42|17.51|128/4|7.38|
|768|8|19.25|8.02|512/8|6.79|
|768|32|20.76|8.24|512/8|7.24|
|768|64|22.86|9.86|512/8|8.89|
|768|96|20.23|11.69|1024/8|8.26|
|768|128|26.04|12.77|256/4|12.23|
|3072|1|15.64|13.55|128/4|6.56|
|3072|8|23.99|9.56|256/8|8.73|
|3072|32|46.68|13.31|256/4|7.69|
|3072|64|45.24|16.46|1024/8|13.82|
|3072|96|10.30|4.08|256/2|3.60|
|3072|128|11.02|4.34|256/2|4.21|

Different shapes were measured in fixed order; absolute comparisons across rows
should not be treated as evidence of scaling. Within-shape randomized comparisons
are more useful. The anomalous magnitude differences reinforce clock/noise limits.
Selected policy uses nearest remaining-column bucket in full GPTQ; no online tuning.

## Full OPT-125M validation

4-bit, blocksize=128, groupsize=128, four 128-token handwritten calibration texts,
seed=0, TF32 off. Same evaluation text and generation as previous experiments.

|variant|two measured seconds|mean seconds|relative to PyTorch|
|---|---|---|---|
|PyTorch|37.302,37.150|37.226|baseline|
|fixed 1024/4|37.406,38.875|38.141|2.46% slower|
|shape-tuned|37.198,38.191|37.695|1.26% slower|

All nine full-model runs (including three warmups) matched the baseline
Transformer layer weight tensors exactly: max error 0, different elements 0.
Evaluation loss remained 0.80615234375. Tiny handwritten evaluation is only a
functional check, not formal quality evaluation. First-use compilation costs
are excluded from measured means and retained as warmup runs in raw JSON.

Conclusion: tuning improves selected microbenchmarks versus fixed 1024, but no
end-to-end speedup was demonstrated. Fixed and tuned differences are small and
noisy. Do not replace production defaults on this evidence. Next priority is
fusing more per-column work or reducing launch count, with stronger repeated
end-to-end measurements, rather than further optimizing only this rank-1 update.

## Reproduce

```bash
cd /mnt/c/gptq
PYTHONPATH=.:experiments HF_HOME=/mnt/c/gptq/.hf-cache HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/mnt/c/gptq/.triton-cache .env-gptq/bin/python -u experiments/tile_sweep.py
```

Files: tile_sweep.py, tile_results.json (raw graph/eager samples and policy),
tile_sweep.log. Earlier experimental result files were preserved.

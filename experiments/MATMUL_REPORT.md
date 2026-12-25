# GPTQ matrix update experiment

RTX 4050 Laptop; Python 3.10; torch 2.5.1+cu124; transformers 4.35.2.
OPT-125M, 4-bit, groupsize 128, four handwritten calibration samples of 128 tokens.
Uses original experiment text, seed 0, TF32 disabled. No packed INT4 inference.
Production gptq.py is unchanged; experiment compiles variants in memory.

One warmup then two measured passes, second pass reversed:

|blocksize|outer update|seconds (both runs)|mean seconds|evaluation loss|
|---|---|---|---|---|
|64|matmul/subtract|40.006,38.467|39.236|0.812500|
|128|matmul/subtract|36.197,36.090|36.143|0.806152|
|256|matmul/subtract|37.271,37.451|37.361|0.791016|
|128|addmm_|37.753,36.930|37.341|0.788574|

No tested variant improves full sequential quantization time. Two repetitions
are exploratory and do not establish statistical significance. Evaluation is a
short repetitive handwritten text, not a representative quality benchmark.
Changing blocksize interacts with dynamic group parameter calculation.
addmm_ changes floating point rounding and can alter quantization decisions.
Different loss values do not establish better model quality or weight equivalence.

Separate synchronized CUDA-event profile of first 768x768 q_proj, real OPT
activations, one 128-token sample, blocksize 128. One warmup, two measurements:

|stage|mean milliseconds|
|---|---|
|Hessian matrix multiplication|0.159|
|Cholesky/inverse/Cholesky|3.066|
|column loop (quantization + rank-1 updates + other column work)|279.995|
|outer-block GEMM and subtraction|0.458|

Profile is diagnostic only: synchronization/event overhead, Python launch gaps,
one projection shape, and different calibration count prevent extrapolation to
full-model stage percentages. It does not isolate rank-1 update alone.
The next candidate is profiling/fusing column-loop kernels, not outer GEMM.
No fused CUDA/Triton kernel or packed inference kernel was implemented here.

Reproduce from WSL:

```bash
cd /mnt/c/gptq
PYTHONPATH=. HF_HOME=/mnt/c/gptq/.hf-cache HF_HUB_OFFLINE=1 .env-gptq/bin/python -u experiments/matmul_experiment.py
PYTHONPATH=. HF_HOME=/mnt/c/gptq/.hf-cache HF_HUB_OFFLINE=1 .env-gptq/bin/python -u experiments/warm_profile.py
```

Raw results: matmul_results.json, warm_profile.json. Logs: matmul.log,
warm_profile.log. All runs completed successfully.

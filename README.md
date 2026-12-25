# GPTQ

This repository contains the code for the ICLR 2023 paper [GPTQ: Accurate Post-training Compression for Generative Pretrained Transformers](https://arxiv.org/abs/2210.17323). 
The current release includes the following features:

* An efficient implementation of the GPTQ algorithm: `gptq.py`
* Compressing all models from the OPT and BLOOM families to 2/3/4 bits, including weight grouping: `opt.py`, `bloom.py`, `zeroShot/`
* Evaluating the perplexity of quantized models on several language generation tasks: `opt.py`, `bloom.py`
* Evaluating the performance of quantized models on several ZeroShot tasks: `zeroShot/`
* A 3-bit quantized matrix full-precision vector product CUDA kernel: `quant_cuda_kernel.cu`, `quant_cuda.cpp`, `setup_cuda.py`
* Benchmarking code for individual matrix-vector products and for language generation with quantized models: `test_kernel.py`, `opt.py`

## New Features

Update July 2023:

* Added `--static-groups` options which determines all group-grids in advance rather than dynamically during quantization, which has the effect that `--act-order` does not require any inference changes (that may cause slowdown) when used together with this option.

Together with the camera ready version of the paper we have added several updates to this repository:

* Slightly adjusted preprocessing of C4 and PTB for more realistic evaluations (used in our updated results); can be activated via the flag `--new-eval`.
* Optimized 3bit kernels, which are considerably faster especially on the A100, e.g. 1.9x -> 3.25x generation speedup for OPT-175B; can be activated via `--faster-kernel`.
* A minimal LlaMa integration (for more complete features see the [GPTQ-for-LLaMA](https://github.com/qwopqwop200/GPTQ-for-LLaMa) repository), which demonstrates two new tricks:`--act-order` (quantizing columns in order of decreasing activation size) and `--true-sequential` (performing sequential quantization even within a single Transformer block). Those fix GPTQ's strangely bad performance on the 7B model (from 7.15 to 6.09 Wiki2 PPL) and lead to slight improvements on most models/settings in general.

Here is a summary of LLaMa results:

| Wiki2 PPL | FP16 | 4bit-RTN | 4bit-GPTQ | 3bit-RTN | 3bit-GPTQ | 3g128-GPTQ |
|:---------:|:----:|:--------:|:---------:|:--------:|:---------:|:----------:|
| LLaMa-7B  | 5.68 | 6.29     | **6.09**  | 25.54    | **8.07**  | 6.61       |
| LLaMa-13B | 5.09 | 5.53     | **5.36**  | 11.40    | **6.63**  | 5.62       |
| LLaMa-30B | 4.10 | 4.54     | **4.45**  | 14.89    | **5.69**  | 4.80       |
| LLaMa-65B | 3.53 | 3.92     | **3.84**  | 10.59    | **5.04**  | 4.17       |

Here is a sample command:

```
python llama.py LLAMA_HF_FOLDER c4 --wbits 4 --true-sequential --act-order --new-eval
```

The `--act-order` heuristic also dramatically improves accuracy on the OPT-66B outlier model: 9.55 to 9.34 and 14.16 to 9.95 PPL on Wiki2 for 4bit and 3bit, respectively.

## Dependencies

* `torch`: tested on v1.10.1+cu111
* `transformers`: tested on v4.21.2 (the LLaMa integration currently requires a main install from source and `sentencepiece`)
* `datasets`: tested on v1.17.0
* (to run 3-bit kernels: setup for compiling PyTorch CUDA extensions, see also https://pytorch.org/tutorials/advanced/cpp_extension.html, tested on CUDA 11.4)

All experiments were run on a single 80GB NVIDIA A100. However, most experiments will work on a GPU with a lot less memory as well.

## Language Generation

### OPT

```
# Compute full precision (FP16) results
CUDA_VISIBLE_DEVICES=0 python opt.py facebook/opt-125m c4
# Run RTN baseline and compute results
CUDA_VISIBLE_DEVICES=0 python opt.py facebook/opt-125m c4 --wbits 4 --nearest
# Run GPTQ and compute results
CUDA_VISIBLE_DEVICES=0 python opt.py facebook/opt-125m c4 --wbits 4 [--groupsize 1024]
````

To run other OPT models replace `opt-125m` with one of: `opt-350m`, `opt-1.3b`, `opt-2.7b`, `opt-6.7b`, `opt-13b`, `opt-66b`.
For the 175B-parameter mode, you have to request access from Meta and then convert it to a local HuggingFace checkpoint using their scripts in `metaseq`.
Once you have such a checkpoint, simply pass its path instead of `facebook/opt-125m`. 

### BLOOM

```
# Compute full precision (FP16) results
CUDA_VISIBLE_DEVICES=0 python bloom.py bigscience/bloom-560m c4
# Run RTN baseline and compute results
CUDA_VISIBLE_DEVICES=0 python bloom.py bigscience/bloom-560m c4 --wbits 4 --nearest
# Run GPTQ and compute results
CUDA_VISIBLE_DEVICES=0 python bloom.py bigscience/bloom-560m c4 --wbits 4 [--groupsize 1024]
````

To run other BLOOM models replace `bloom-560m` with one of: `bloom-1b1`, `bloom-1b7`, `bloom-3b`, `bloom-7b1`, `bloom`.

## ZeroShot

See `zeroShot/` folder.

## 3-bit CUDA Kernels 

```
# Install kernels
python setup_cuda.py install

# Benchmark performance for FC2 layer of OPT-175B
CUDA_VISIBLE_DEVICES=0 python test_kernel.py

# Benchmark language generation with 3-bit OPT-175B:
# OPT175B denotes the name of the folder with the HuggingFace OPT-175b checkpoint (see above)

# Save compressed model
CUDA_VISIBLE_DEVICES=0 python opt.py OPT175B c4 --wbits 3 --save opt175-3bit.pt
# Benchmark generating a 128 token sequence with the saved model
CUDA_VISIBLE_DEVICES=0 python opt.py OPT175B c4 --load opt175b-3bit.pt --benchmark 128
# Benchmark FP16 baseline, note that the model will be split across all listed GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3,4 python opt.py OPT175B c4 --benchmark 128
```

Please note that our 3-bit kernels are currently only optimized for OPT-175B running on 1xA100 or 2xA6000 and may thus yield suboptimal performance on smaller models or on other GPUs.

## Cite

If you found this work useful, please consider citing:

```
@article{frantar-gptq,
  title={{GPTQ}: Accurate Post-training Compression for Generative Pretrained Transformers}, 
  author={Elias Frantar and Saleh Ashkboos and Torsten Hoefler and Dan Alistarh},
  year={2022},
  journal={arXiv preprint arXiv:2210.17323}
}
```

## Local GPTQ Optimization Experiments

The following experiments were run locally on an NVIDIA RTX 4050 Laptop GPU
(6 GB VRAM) under WSL Ubuntu, using Python 3.10, PyTorch 2.5.1+cu124,
Transformers 4.35.2, and Triton 3.1.0.

Unless stated otherwise, experiments used `facebook/opt-125m`, 4-bit asymmetric
per-channel quantization, block size 128, group size 128, seed 0, and four
handwritten English calibration sequences of 128 tokens each. TF32 was disabled.
These are functional and performance experiments, not standard accuracy benchmarks.
Weights remain dequantized FP16 values; no packed INT4 inference was implemented.

### Experiments and Code Changes

| Experiment | Implementation changes | Main observation |
|---|---|---|
| Initial OPT-125M smoke test | Added [`experiments/small_opt.py`](experiments/small_opt.py), reusing `opt.opt_sequential()` with a short sequence length and small calibration set; evaluated loss and generation before/after quantization. | Quantized 72 linear modules successfully; evaluation loss changed from 0.7632 to 0.8062. |
| Stage profiling and block-size/GEMM comparison | Added [`experiments/matmul_experiment.py`](experiments/matmul_experiment.py) and [`experiments/warm_profile.py`](experiments/warm_profile.py). Instrumented an experimental GPTQ class and compared block sizes 64/128/256 and in-place `addmm_` for the block-external update. | Original block size 128 averaged 36.14 s; neither other block sizes nor `addmm_` improved total time. A warmed single-projection profile identified the column loop as the main measured stage. |
| Rank-1 update fusion, tiling, and coalescing | Added [`experiments/rank1_kernels.py`](experiments/rank1_kernels.py) and [`experiments/rank1_experiment.py`](experiments/rank1_experiment.py). Replaced `W1[:, i:] -= err[:, None] @ h[None, :]` with a Triton kernel that directly computes and stores `W - err * h`; compared strided/coalesced indexing and tiles 256/1024 with 4 warps. | Some microbenchmarks improved substantially, but the initial approximately 5% full-model gain was not stable in later tests. |
| Rank-1 tile/warp sweep and revised profiling | Added [`experiments/tile_sweep.py`](experiments/tile_sweep.py); exposed `num_warps` in the rank-1 wrapper. Swept tiles 128/256/512/1024/2048 and compatible warp counts across 12 shapes. Compared eager CUDA-event timing with 100-update CUDA Graph timing, using five randomized rounds. | Full-model means: PyTorch 37.23 s, fixed 1024/4 38.14 s, shape-selected settings 37.69 s. No overall speedup demonstrated. |
| Per-column kernel fusion | Added [`experiments/column_fusion.py`](experiments/column_fusion.py) and [`experiments/fusion_experiment.py`](experiments/fusion_experiment.py). Fused quantization, dequantization, normalized error, diagnostic loss, block-internal weight update, and result stores into one kernel per column. Each program owns 8 output rows. Explicit Hessian strides handle column-major Cholesky output. | PyTorch averaged 39.37 s, rank-1-only fusion 39.31 s, and per-column fusion 5.64 s: approximately 6.98x faster quantization. Tested Transformer weight tensors matched exactly. |
| Tiling and memory layout after per-column fusion | Added [`experiments/fused_tiled_kernel.py`](experiments/fused_tiled_kernel.py) and [`experiments/fused_tile_sweep.py`](experiments/fused_tile_sweep.py). Swept 1/2/4/8/16/32 rows per program, warp counts, and row-major/column-major working-weight layouts: 72 configurations. Added a program-wide barrier after an intermediate-error correctness test exposed a synchronization hazard. | With the barrier enabled for all compared variants, fixed row-major 8/4 averaged 6.20 s, tuned row-major 8.08 s, and tuned column-major 6.83 s. Some Graph timings improved, but full-model performance did not. |

### How Experimental Variants Are Applied

The original `gptq.py` and `opt.py` have not been modified. Experiment scripts
read the original GPTQ class, replace selected operations in an in-memory copy,
and assign the experimental class to `opt.GPTQ` before invoking the existing
sequential quantization pipeline. This keeps the original algorithm available as
a baseline. The per-column Triton kernels are specialized for the tested 4-bit
FP32 working-matrix path and are not general replacements for every GPTQ mode.

The per-column fusion retains group scale/zero calculation, Hessian accumulation,
Cholesky factorization, and block-external GEMM in PyTorch. Columns still execute
sequentially with one launch per column. Diagnostic loss is retained and does not
participate in weight compensation; the normalized error does.

Correctness checks compare intermediate tensors and final quantized Transformer
weight tensors. Successful final fusion experiments produced identical tested
weights and evaluation loss (0.80615234375). This does not guarantee equivalence
for untested models, quantization modes, or hardware.

### Timing Interpretation and Reports

Full-model times measure `opt_sequential()`, including calibration forwards and
layer transfers, but excluding model loading and before/after evaluation. Each
full-model comparison uses warmup runs followed by two measured runs per variant.
GPU clocks, thermals, and Windows/WSL scheduling were not controlled. Results from
separate experiment rounds should not be treated as a single controlled ranking.
In particular, the later fused tiling baseline includes an added barrier and is
not identical to the earlier barrier-free fusion kernel.

The strongest observed improvement came from fusing more of the per-column work,
not from tile tuning alone. Benefits can include fewer launches, intermediate
memory accesses, and tensor-dependent host/device synchronization; their individual
contributions have not been isolated. These are quantization-speed results, not
inference-speed results.

Detailed settings, raw timing files, limitations, and reproduction commands:

- [Block-size/GEMM and stage profiling report](experiments/MATMUL_REPORT.md)
- [Initial rank-1 tiling/coalescing report](experiments/RANK1_REPORT.md)
- [Rank-1 tile/warp sweep report](experiments/TILE_REPORT.md)
- [Per-column fusion report](experiments/FUSION_REPORT.md)
- [Post-fusion tiling/layout report](experiments/FUSED_TILE_REPORT.md)

For example, run the per-column fusion comparison from WSL:

```bash
cd /mnt/c/gptq
PYTHONPATH=.:experiments HF_HOME=/mnt/c/gptq/.hf-cache HF_HUB_OFFLINE=1 \
TRITON_CACHE_DIR=/mnt/c/gptq/.triton-cache \
.env-gptq/bin/python -u experiments/fusion_experiment.py
```

This command assumes the local environment and model cache have already been
created. Experiment scripts save logs/results under `experiments/`; see each
report for its output filenames.

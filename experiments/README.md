# OPT-125M GPTQ smoke experiment

WSL environment: `/mnt/c/gptq/.env-gptq` (Python 3.10).
Dependencies: torch==2.5.1 (cu124), transformers==4.35.2, numpy==1.26.4.

Run from WSL:

```bash
cd /mnt/c/gptq
PYTHONPATH=. HF_HOME=/mnt/c/gptq/.hf-cache .env-gptq/bin/python -u experiments/small_opt.py
```

Outputs: `experiments/result.json`. First run downloads facebook/opt-125m.
Uses 4 handwritten English calibration sequences, 128 tokens each, seed 0,
4-bit GPTQ, group size 128, and the repository's sequential quantization code.
Reports before/after loss, perplexity on a separate short handwritten text,
greedy generation, number of quantized layers and quantization time.
This is a functional smoke experiment, not a representative benchmark.
Weights remain dequantized FP16: no packed INT4 storage or inference speedup.
The optional original 3-bit CUDA extension is not needed.

# Morse: Full NVFP4 Pretraining with Near-Optimal Unbiased Gradients

**Website:** [morse-nvfp4-pretraining.github.io](https://morse-nvfp4-pretraining.github.io/)  
**NVIDIA GTC Poster:** [morse-nvfp4-pretraining.github.io/poster/](https://morse-nvfp4-pretraining.github.io/poster/) ([Vector PDF](https://morse-nvfp4-pretraining.github.io/poster.pdf))  
**Interactive NVFP4 Sandbox & Blackwell B200 ROI Calculator:** [morse-nvfp4-pretraining.github.io/neurips/](https://morse-nvfp4-pretraining.github.io/neurips/)  
**LLM / AI-Agent Markdown Reference:** [llms.txt](https://morse-nvfp4-pretraining.github.io/llms.txt) · [llms-full.txt](https://morse-nvfp4-pretraining.github.io/llms-full.txt)

*Vincent Counathe (Cornell University), David Hartmann (Lambda), Chuan Li (Lambda), Christopher De Sa (Cornell University)*

---

## Overview

**Morse** (*Mean-corrected, Orthogonally Rotated, Scale-shifted Encoding*) is a near-optimal unbiased 4-bit (**NVFP4**) gradient encoder for large language model (LLM) pretraining on **NVIDIA Blackwell** GPUs. By separating bias removal (dense random orthogonal rotation + random power-of-two tensor-scale shift + one offline constant correction) from error reduction (deterministic best-of-four E4M3 microscale search), **Morse-4d** runs **100% of linear layers natively in NVFP4** with **zero BF16 fallback layers**, no new hyperparameters, and drop-in **NVIDIA Transformer Engine** compatibility.

## Headline Results

| Metric | Morse-4d (Full NVFP4) | Baseline |
| --- | --- | --- |
| Linear-layer GEMMs in NVFP4 | **100%** (0% BF16) | 83% (NVIDIA mixed NVFP4) |
| Error above unbiased NVFP4 GEMM floor | **3.2%** (4% above biased rounding floor) | 41% (Quartet II / MS-EDEN), 238% (unbiased SR) |
| Backward-pass gradient bias at 100 tpp | **0.5%** (0.3–0.7% across all 24 layers) | 10.4% (NVIDIA mixed NVFP4) |
| Controlled pretraining BF16 loss gap (20 tpp; Qwen3.5, Llama-3.2, Gemma-3; Muon & AdamW) | **−46% to −54%** vs. NVIDIA full NVFP4 | Beats NVIDIA full, NVIDIA mixed, and Quartet II |
| Long-run BF16 loss gap (Qwen3.5-0.8B, 100 tpp / 75.2B tokens) | **−45%** before LR decay · **−36%** after decay | vs. NVIDIA mixed NVFP4 (4 of 24 layers in BF16) |
| Llama-3.1 405B linear-layer speedup on 1× B200 | **3.2×** over BF16 · **1.3×** over NVIDIA mixed | 2.40× (NVIDIA mixed), 2.96× (Quartet II) |

## Citation

```bibtex
@article{counathe2026morse,
  title={Morse: Full NVFP4 Pretraining with Near-Optimal Unbiased Gradients},
  author={Counathe, Vincent and Hartmann, David and Li, Chuan and De Sa, Christopher},
  year={2026},
  url={https://morse-nvfp4-pretraining.github.io/}
}
```

# Computer Vision & Deep Learning — Workshop

Hands-on experiments with **CLIP embeddings**, **zero-shot classification**,
**vision-language model probing (LLaVA-1.5)**, and **video understanding**.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-latest-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

This notebook explores how multimodal models represent images and text in a
shared embedding space, and how well they reason about images and video.

| Section | Topic | Key result |
|---|---|---|
| 0 | Setup | Tesla T4, PyTorch 2.14, CUDA 13 |
| 1 | Cosine similarity, contrastive loss, token budget | Verified pen-and-paper answers |
| 2 | CLIP in practice | 88.8% zero-shot CIFAR-10 (base), 97.4% (large) |
| 3 | Probing LLaVA-1.5-7B (4-bit) | Capability + hallucination + prompt sensitivity |
| 4 | Video understanding | Frame-sampling / token-budget experiments |

## Key Findings

### CLIP zero-shot classification (CIFAR-10, 500 images)
- Bare class name: **87.4%**
- `"a photo of a {}."`: **88.8%**
- Prompt ensemble: **88.8%**
- CLIP ViT-L/14: **97.4%** (27.5s vs 2.3s on T4)

### Modality gap
- Image–text similarity (correct class): **0.257**
- Image–image similarity (same class): **0.830**
- Confirms CLIP's image and text embeddings occupy separate cones.

### CLIP failure modes
- **Attribute binding**: diagonal ≈ off-diagonal → CLIP does not reliably
  bind colors to objects.
- **Spatial relations**: left/right prompt fails (near-zero margin).

### VLM probing (LLaVA-1.5-7B, 4-bit)
- Hallucination rate on POPE-style probes: **0.67**
- Prompt mitigation improved accuracy 0.20 → 0.60 but did not reduce
  hallucination rate on absent objects.
- Typographic attack: CLIP classified an apple labelled "iPod" as
  **iPod (98.5%)** — text overrides visual content.

### Video token budgets
- 10 min @ 1 fps, 196 tokens/frame = **117,600 tokens** (pool=2 → 29,400)
- Full vs. divided attention: 2,458,624 vs 319,872 pairs (8 frames)


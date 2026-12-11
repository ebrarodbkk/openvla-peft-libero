# Parameter-Efficient Adaptation of Pretrained Vision-Language-Action Models for Robotic Manipulation

Graduate term project for **BLG - Deep Learning** at **Istanbul Technical University (İTÜ)**, investigating parameter-efficient fine-tuning (**LoRA** vs. **DoRA**) of **OpenVLA-7B** on **LIBERO** robotic manipulation tasks using the **UHEM Altay HPC** cluster[cite: 1, 2, 3, 4].

## Authors
- **Ebrar Ödübek** (odubek19@itu.edu.tr)[cite: 1]
- **Anıl Can Ateş** (atesa19@itu.edu.tr)[cite: 1]

## Overview
Foundational Vision-Language-Action (VLA) models capture broad visual-language priors but often suffer from low zero-shot success rates on spatially precise manipulation tasks due to domain shift and action-space alignment gaps[cite: 1, 2, 3]. In this study:
1. LIBERO demonstrations were converted to **RLDS** format with no-op frame filtering, focusing on two tasks: `"turn on the stove"` and `"put the bowl on the stove"`[cite: 1, 2].
2. Pretrained `openvla/openvla-7b` was evaluated in a **zero-shot** setting and fine-tuned for **100,000 steps** using **LoRA** and **DoRA** (`r=32`, `lora_alpha=16`, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`)[cite: 1, 2, 3].
3. Closed-loop evaluations were conducted in LIBERO (10 trials per task, up to 2,000 steps)[cite: 3, 4, 10].

## Architecture & Benchmark Overview

### OpenVLA-7B Architecture
![OpenVLA Architecture](assets/openvla_model_2.jpg)[cite: 20]

### LIBERO Task Suites
![LIBERO Benchmark Suites](assets/LIBERO_2.jpg)[cite: 19]

## Experimental Results (100k Steps, 10 Trials / Task)

| Task | Policy | Success Rate | Avg. Steps |
| :--- | :--- | :---: | :---: |
| `turn on the stove` | Zero-Shot | 0.0% | N/A |
| `turn on the stove` | LoRA (100k) | 10.0% | 344.0 |
| `turn on the stove` | DoRA (100k) | 20.0% | 255.5 |
| `put the bowl on the stove` | Zero-Shot | 0.0% | N/A |
| `put the bowl on the stove` | LoRA (100k) | 0.0% | N/A |
| `put the bowl on the stove` | DoRA (100k) | 0.0% | N/A |[cite: 3, 4]

- **Compute & Stack:** UHEM Altay HPC (`NVIDIA A100-SXM4-80GB`, `AMD EPYC 7742`), Python 3.10, PyTorch 2.x, Transformers 4.40.0, PEFT, TFDS, Slurm[cite: 3, 11, 12].

## Qualitative Rollout Comparison
| Method | Rollout Comparison (`a` vs. `b`) |
| :--- | :--- |
| **DoRA** | ![DoRA Rollout Comparison](assets/birlesik_resim_dora.png) |
| **LoRA / Baseline** | ![Rollout Comparison](assets/birlesik_resim.png)[cite: 17, 18]

## Repository Structure
```text
├── assets/
│   ├── birlesik_resim_dora.png
│   ├── birlesik_resim.png
│   ├── LIBERO_2.jpg
│   └── openvla_model_2.jpg
├── scripts/
│   ├── train_lora_100k.py
│   ├── train_dora_100k.py
│   └── eval_closed_loop_dora.py
├── slurm/
│   ├── run_lora_train_100k.sh
│   └── run_eval_100k.sh
├── .gitignore
├── requirements.txt
└── README.md
```[cite: 10, 11, 12, 13, 14, 17, 18, 19, 20]

## Usage
### Slurm Training & Evaluation (UHEM Altay)
```bash
sbatch slurm/run_lora_train_100k.sh
sbatch slurm/run_eval_100k.sh
```[cite: 11, 12]

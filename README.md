# Typicality-Aware RLHF: Preventing Mode Collapse at Training Time

Official code for the paper **"Preventing Mode Collapse at Training Time: A Typicality-Aware RLHF Objective"**.

## Overview

Post-training alignment (RLHF) provably reduces the output diversity of large language models — a phenomenon known as **mode collapse**. Building on the *typicality bias* account of Verbalized Sampling (VS), we observe that the KL-regularized RLHF optimum **sharpens** the base distribution as `π* ∝ π_ref^γ · exp(r_true/β)` with `γ = 1 + α/β > 1`.

This repository implements a **single anti-sharpening principle** applied at three layers:

| Layer | Method | Mechanism |
|---|---|---|
| Prompt | VS (baseline) | verbalize a distribution (empirical heuristic) |
| Decoding | **TDS** | divide by `π_ref^(γ−1)` (exact inverse) |
| Training | **TDR / Entropy-Regularized Objective** | remove `α·log π_ref` from the objective (prevention) |

Both the training-time objective (model-level) and the TDS decoding operator (algorithmic) are provided, with closed-form proofs in the paper and a synthetic numerical verification in this repo.

## Repository structure

```
typicality-aware-rlhf/
├── numerical_verification/     # Synthetic verification (NO GPU required)
│   ├── verify_tds.py           #   TDS de-sharpening mechanism
│   └── verify_training.py      #   TDR / entropy-regularized objectives
├── tds/                        # TDS decoding (GPU + open-weight models)
│   ├── token_level.py          #   token-level TDS (contrastive-style)
│   ├── sequence_level.py       #   sequence-level TDS (re-ranking)
│   └── gamma_estimation.py     #   γ estimation (grid search / entropy matching)
├── training/                   # Training-time objective (GPU + TRL)
│   ├── tdr_reward.py           #   Typicality-Debiased Reward
│   ├── entropy_objective.py    #   entropy-regularized objective
│   └── train_ppo.py            #   PPO training with TDR / entropy bonus
├── evaluation/                 # Metrics
│   ├── diversity.py            #   semantic / lexical diversity
│   ├── fidelity.py             #   KL(p‖π_ref), entropy gap
│   └── quality.py              #   LLM-as-judge quality
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/<your-username>/typicality-aware-rlhf.git
cd typicality-aware-rlhf
pip install -r requirements.txt
```

The numerical verification requires only `numpy`. The decoding and training code additionally requires `torch`, `transformers`, and (for training) `trl`.

## Quick start: numerical verification (no GPU)

These scripts reproduce the paper's closed-form claims on a synthetic Zipf reference distribution, in seconds, on a CPU:

```bash
# TDS de-sharpening: exact recovery of pi_ref, monotone diversity knob, KL optimality
python numerical_verification/verify_tds.py

# Training-time objectives: TDR recovers pi_ideal; entropy bonus (eta=alpha) gives gamma_eff = 1
python numerical_verification/verify_training.py
```

Expected output (abridged):

```
H(pi_ref)              = 4.2275 nat   (base entropy)
H(pi*_RLHF)            = 1.0719 nat   (sharpened, collapse)
H(pi*_TDR)             = 2.9608 nat   (de-biased reward = pi_ideal)
H(pi*_EntropyReg,eta=a)= 3.4307 nat   (entropy-regularized, no sharpening)
KL(pi*_TDR || pi_ideal)      = 0.000e+00   (exact recovery)
Estimated effective sharpening exponent of pi*_ER on S: gamma_eff = 1.0000
```

## TDS decoding (GPU)

Token-level TDS re-weights the aligned model against the base model at each decoding step:

```python
from tds.token_level import tds_generate

text = tds_generate(
    prompt="Write a poem about rain.",
    aligned_model="meta-llama/Llama-3.1-8B-Instruct",
    base_model="meta-llama/Llama-3.1-8B",     # the reference pi_ref
    gamma_hat=2.0,                            # de-sharpening strength
    max_new_tokens=256,
)
```

Sequence-level TDS re-ranks a candidate set (e.g., sampled from VS) with principled logit-based weights:

```python
from tds.sequence_level import tds_rerank

best = tds_rerank(
    prompt="Write a poem about rain.",
    candidates=candidates,                    # list of candidate strings
    aligned_model="meta-llama/Llama-3.1-8B-Instruct",
    base_model="meta-llama/Llama-3.1-8B",
    gamma_hat=2.0,
)
```

## Training-time objective (GPU + TRL)

```python
from training.train_ppo import train

train(
    base_model="meta-llama/Llama-3.1-8B",
    reward_model="<your-reward-model>",
    method="tdr",            # "tdr" (de-biased reward) or "entropy" (entropy bonus)
    alpha=1.0,               # typicality-bias strength (estimate from preference data)
    beta=1.0,                # KL coefficient
)
```

## Evaluation

```python
from evaluation.diversity import semantic_diversity, distinct_n
from evaluation.fidelity import kl_to_reference, entropy_gap

semantic_diversity(responses)         # 1 - mean pairwise cosine similarity
distinct_n(responses, n=2)            # distinct-n
kl_to_reference(responses, base_model)  # KL(p_method ‖ pi_ref)
```

## Citation

If you find this code useful, please cite:

```bibtex
@article{tds2026,
  title={Preventing Mode Collapse at Training Time: A Typicality-Aware RLHF Objective},
  author={Anonymous},
  year={2026},
  note={Code: https://github.com/<your-username>/typicality-aware-rlhf}
}
```

## License

MIT License. See `LICENSE`.

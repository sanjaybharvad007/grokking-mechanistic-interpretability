# Mechanistic Interpretability of Grokking

**Reverse-engineering the algorithm a small transformer learns for modular arithmetic, and using it to explain why generalisation arrives long after memorisation.**

A one-layer transformer trained on half of all pairs `(a, b)` for `a + b mod 67` reaches 100% training accuracy at step 125 and stays near 50% on held-out pairs for hundreds of steps. Held-out accuracy reaches 99% only at step 975. This repository trains that model on a laptop CPU, opens it up, and shows what happened in between.

Everything here is a from-scratch reproduction and extension of two papers: [Power et al. (2022)](https://arxiv.org/abs/2201.02177), who reported grokking, and [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217), who reverse-engineered it. The model, the hook system, the Fourier analysis, the interventions, the probes, the sparse autoencoder and the experiment pipeline are written in this repository; no interpretability library is used. Every number below was produced by `python -m grokking all` and is stored in [`results/`](results/).

![Training and held-out loss and accuracy](results/figures/fig1_grokking_curve.png)

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Background](#2-background)
3. [Setup](#3-setup)
4. [Results](#4-results)
   - [4.1 The phenomenon](#41-the-phenomenon)
   - [4.2 The embedding is a handful of sine waves](#42-the-embedding-is-a-handful-of-sine-waves)
   - [4.3 Neurons are tuned to single frequencies](#43-neurons-are-tuned-to-single-frequencies)
   - [4.4 The output is a sum of clocks](#44-the-output-is-a-sum-of-clocks)
   - [4.5 Where the sum is computed](#45-where-the-sum-is-computed)
   - [4.6 Causal tests](#46-causal-tests)
   - [4.7 The circuit forms before the model generalises](#47-the-circuit-forms-before-the-model-generalises)
   - [4.8 Seeds](#48-seeds)
   - [4.9 Weight decay and training-set size](#49-weight-decay-and-training-set-size)
   - [4.10 Other operations](#410-other-operations)
   - [4.11 A sparse autoencoder does not recover the structure](#411-a-sparse-autoencoder-does-not-recover-the-structure)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [The library](#9-the-library)
10. [Interactive explorer](#10-interactive-explorer)
11. [Testing](#11-testing)
12. [References](#12-references)

---

## 1. Summary of findings

| # | Claim | Evidence |
|---|---|---|
| 1 | The model memorises at step 125 and generalises at step 975, a 7.8× delay. Across five seeds the delay is 9.1× (95% interval 7.8–11.2). | §4.1, §4.8 |
| 2 | After training, four frequencies (4, 15, 16, 22) hold 88% of the embedding's non-constant norm. At initialisation the top five hold 17%; a flat spectrum would give 15%. | §4.2 |
| 3 | 63% of the 512 MLP neurons put at least 85% of their variance on one frequency. Every one of those uses one of the four key frequencies. At initialisation none do. | §4.3 |
| 4 | Four terms of the form `cos(2πk(a+b−c)/67)` explain 97.5% of the variance of the model's logits and predict the same answer as the model on 100% of held-out pairs. The other 29 frequencies together explain less than 0.0001%. | §4.4 |
| 5 | Removing the four key frequencies from the embedding takes held-out accuracy from 100% to 1.5% (chance). Removing four random other frequencies, 20 times, never costs a single example. Keeping only the key frequencies keeps 100%. | §4.6 |
| 6 | The clock circuit is built while held-out accuracy sits near 50%. By step 422 it explains half of the logit variance; held-out accuracy is 52%. | §4.7 |
| 7 | Without weight decay the model never generalises in 6,000 steps. Tripling weight decay brings generalisation forward from step 975 to 425. | §4.9 |
| 8 | A model trained on multiplication has a flat spectrum in the ordinary token order (Gini 0.03) and a sparse one once tokens are reordered by discrete logarithm (Gini 0.84). | §4.10 |
| 9 | **Negative result.** A sparse autoencoder trained on the MLP activations reconstructs 94–98% of their variance but none of its features is single-frequency. | §4.11 |
| 10 | **Negative result.** Subtraction did not generalise within 6,000 steps under the settings that work for addition (78% held-out accuracy). | §4.10 |

Claims 1–7 replicate Nanda et al. at a smaller modulus. Claims 8–10 and the layer-by-layer measurements in §4.5 are this repository's own experiments.

---

## 2. Background

**Grokking.** Power et al. trained small transformers on tables of binary operations such as `a + b mod p`, holding out part of the table. Training accuracy reached 100% quickly. Held-out accuracy stayed at chance for a long time and then rose to 100%, sometimes orders of magnitude later. The loss curves give no hint of why.

**The mechanistic account.** Nanda et al. found that the generalising network computes modular addition with trigonometry. Write `w = 2πk/p` for a frequency `k`. The network:

1. embeds each input as `cos(wa), sin(wa)` and `cos(wb), sin(wb)` for a few frequencies `k`;
2. multiplies them in the MLP to obtain `cos(w(a+b))` and `sin(w(a+b))`, using the angle-addition identities;
3. scores every candidate answer `c` with `cos(w(a+b−c)) = cos(w(a+b))cos(wc) + sin(w(a+b))sin(wc)`, which is largest when `c = a + b mod p`.

Each frequency is a clock hand that points at the right answer. One clock is ambiguous between nearby answers; several clocks at different frequencies agree only at the correct one.

**Why the delay.** With this account in hand, training splits into three phases. The network first memorises the training pairs. Weight decay then makes the memorised solution expensive, and the cheaper trigonometric solution grows alongside it. When the trigonometric solution is strong enough, weight decay removes what is left of the memorised one and held-out loss falls. The second phase is invisible in the loss curves. It is visible in the weights, which is what §4.7 measures.

---

## 3. Setup

**Task.** All `67² = 4,489` pairs `(a, b)`, input as three tokens `a b =`, target `a + b mod 67`. Half the pairs are used for training (2,244) and half held out (2,245), split by a seeded shuffle.

**Model.** One transformer block, 214,912 parameters.

| | |
|---|---|
| Residual width | 128 |
| Attention heads | 4 (width 32 each) |
| MLP width | 512, ReLU |
| Normalisation | none |
| Positional embedding | learned |
| Unembedding | separate from embedding |
| Output | read at the `=` position only |

Layer norm is left out and the unembedding is untied so that every step from token to logit is a matrix product or a ReLU. That keeps the analysis exact.

**Training.** Full-batch AdamW, learning rate 0.001, weight decay 1.0, betas (0.9, 0.98), cross-entropy computed in float64. Training stops 1,500 steps after held-out accuracy first stays above 99%, or at 6,000 steps. Sixty model snapshots are saved per run, spaced logarithmically.

**Definitions.** A run has *memorised* at the first evaluation where training accuracy is at least 99% and stays there for three evaluations. It has *generalised* at the first evaluation where held-out accuracy does the same. Evaluations happen every 25 steps, so both are accurate to 25 steps.

**Compute.** Sixteen runs, 79 CPU-minutes in total on two cores, no GPU. The analysis takes 72 seconds.

**Why p = 67.** Nanda et al. used `p = 113` and 30% of the data on a GPU for 40,000 steps. That does not fit a CPU budget. With `p = 67` and 50% of the data the model generalises in about 1,000 steps, and a full sweep runs in under an hour. At 30% of the data it did not generalise within 6,000 steps (§4.9).

---

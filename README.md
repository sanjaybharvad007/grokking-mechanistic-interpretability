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

## 4. Results

### 4.1 The phenomenon

The figure at the top of this page is the baseline run. Training loss falls below 0.02 by step 125. Held-out loss rises from 4.2 to 6.7 over the same steps, then declines slowly. Held-out accuracy pauses near 48% for roughly 400 steps before climbing.

| | Step | Train loss | Held-out loss |
|---|---:|---:|---:|
| Start | 0 | 4.22 | 4.23 |
| Memorised | 125 | 0.015 | 6.73 |
| Generalised | 975 | 5.8 × 10⁻⁷ | 0.0094 |
| End | 2,475 | 7.3 × 10⁻⁸ | 1.9 × 10⁻⁶ |

The plateau is at 48% rather than chance because half the table is in the training set and the task is symmetric: a model that has memorised `(a, b)` and treats its two inputs alike gets `(b, a)` for free. §4.5 shows that the attention layer does treat them alike.

### 4.2 The embedding is a handful of sine waves

The embedding matrix has one row per token. Take its discrete Fourier transform down the token axis and ask how much of the norm sits at each frequency.

![Embedding spectrum before and after training](results/figures/fig2_embedding_spectrum.png)

| | At initialisation | After training |
|---|---:|---:|
| Share of norm in the top five frequencies | 16.8% | 90.0% |
| Gini coefficient of the spectrum | 0.045 | 0.821 |
| Frequencies holding at least 5% each | none | 4, 15, 16, 22 |

Those four *key frequencies* hold 88.4% of the non-constant norm. A flat spectrum would put 15.2% in any five frequencies. Which frequencies are chosen depends on the seed (§4.8).

### 4.3 Neurons are tuned to single frequencies

Each MLP neuron's activation is a function on the 67 × 67 grid of inputs. A two-dimensional Fourier transform of that grid says which frequencies the neuron responds to. A neuron is called *clean* if at least 85% of its variance belongs to one frequency.

![Neuron frequency attribution](results/figures/fig3_neuron_frequencies.png)

- 321 of 512 neurons (62.7%) are clean. The median neuron puts 91.8% of its variance on its best frequency.
- All 321 use a key frequency: 79 use frequency 4, 82 use 15, 83 use 16 and 77 use 22.
- At initialisation, no neuron is clean.

The network has divided its neurons almost evenly between the four clocks.

### 4.4 The output is a sum of clocks

If the account in §2 is right, the logit for answer `c` on input `(a, b)` should be close to

```
logit(a, b, c)  ≈  Σ_k  A_k · cos(2πk(a + b − c)/67)       k ∈ {4, 15, 16, 22}
```

after removing the per-input mean, which does not affect the prediction. Projecting the network's full 67 × 67 × 67 logit tensor onto those four directions gives:

| Frequency | Share of logit variance |
|---:|---:|
| 16 | 46.9% |
| 22 | 18.7% |
| 4 | 18.2% |
| 15 | 13.7% |
| **Total** | **97.5%** |

The same projection onto the 29 non-key frequencies explains 8 × 10⁻⁷ of the variance. On the untrained network the four key directions explain 2 × 10⁻⁸.

The four-term formula, used as a model in its own right, agrees with the network's prediction on 100% of inputs and reaches a held-out loss of 2.2 × 10⁻⁸, which is lower than the network's own 1.9 × 10⁻⁶. The 2.5% of logit variance the formula leaves out makes the network slightly worse, not better.

### 4.5 Where the sum is computed

Two measurements locate the step where information about `a` and `b` separately becomes information about `a + b`.

**Sum-dependence.** For any activation, average it over all inputs sharing the same value of `a + b mod 67` and ask what fraction of its variance survives. A value of 1 means the activation depends on the inputs only through the answer.

| Layer | Variance explained by `a + b` alone |
|---|---:|
| After attention | 2.3% |
| MLP neurons | 13.0% |
| MLP output | 95.2% |
| Residual stream after MLP | 88.6% |
| Logits | 98.0% |

Individual neurons are not functions of the sum: the median neuron is 12% sum-dependent. The output weights of the MLP combine them into directions that are. The answer becomes readable in one linear map, between the neurons and the MLP output.

**Linear probes.** A ridge-regression probe is fitted on training pairs and scored on held-out pairs. It tries to read two kinds of target at the key frequencies: `cos(wa) + cos(wb)`, which is linear in the embeddings, and `cos(w(a+b))`, which needs a product.

![Linear probes for the sum](results/figures/fig9_probes.png)

| Read from | `cos(wa) + cos(wb)` | `cos(w(a+b))` | `cos(w(a+b))`, untrained model |
|---|---:|---:|---:|
| After attention | 0.99 | 0.36 | −0.05 |
| MLP neurons | 1.00 | 0.98 | −0.12 |
| After MLP | 0.99 | 0.98 | −0.05 |

The wave of the sum goes from R² = 0.36 to 0.98 across the MLP's nonlinearity. At non-key frequencies it stays below 0.10 at every layer. The 0.36 after attention was not expected; it means the attention layer already carries part of the product, most likely through the interaction between attention weights and values, and it is not investigated further here.

A probe for one input alone, `cos(wa)`, scores 0.48 after attention. Each head splits its attention between the two number tokens almost evenly (between 49.7% and 50.0% on each, and under 0.3% on `=`), so the model keeps the symmetric combination of its inputs and discards which was first. For a commutative operation that is the right thing to throw away.

### 4.6 Causal tests

Sections 4.2–4.5 are correlational. The interventions below edit the model and measure held-out accuracy.

![Frequency ablations](results/figures/fig5_interventions.png)

**Editing the embedding's frequencies.**

| Intervention | Held-out accuracy | Held-out loss |
|---|---:|---:|
| None | 100% | 1.9 × 10⁻⁶ |
| Remove the 4 key frequencies | 1.5% | 20.3 |
| Remove 4 random non-key frequencies (mean of 20 draws) | 100% | 5.0 × 10⁻⁶ |
| Keep only the 4 key frequencies (remove the other 29) | 100% | 1.7 × 10⁻⁴ |
| Remove frequency 16 only | 33.8% | 7.28 |
| Remove frequency 22 only | 48.5% | 4.20 |
| Remove frequency 4 only | 61.6% | 1.80 |
| Remove frequency 15 only | 98.5% | 0.049 |

The key frequencies are necessary: without them the model is at chance (1/67 = 1.5%). They are sufficient: nothing else in the embedding is needed for a correct answer. The worst of the 20 random controls still scored 100%. The order of the single-frequency ablations matches the order of the logit shares in §4.4, with frequency 16 the most important under both measures.

**Mean-ablating attention heads.** Replacing a head's output with its average over all inputs:

| Head ablated | Held-out accuracy |
|---|---:|
| 0 | 83.5% |
| 1 | 95.8% |
| 2 | 76.5% |
| 3 | 81.4% |
| All four | 1.4% |

No single head is essential. The computation is spread across them.

### 4.7 The circuit forms before the model generalises

Two *progress measures* from Nanda et al. are computed at each of the 60 snapshots, using the final model's key frequencies:

- **Restricted loss**: loss on all pairs when the logits are replaced by their projection onto the four clock directions. It measures how good the clock circuit is on its own.
- **Excluded loss**: training loss when that projection is subtracted out. It measures how well the model fits its training data *without* the clock, which is to say by memorisation.

![Progress measures over training](results/figures/fig4_progress_measures.png)

| Step | Held-out accuracy | Held-out loss | Restricted loss | Excluded loss | Logit variance from clock |
|---:|---:|---:|---:|---:|---:|
| 0 | 1% | 4.23 | 4.20 | 4.22 | 0% |
| 130 | 45% | 6.73 | 0.64 | 2.20 | 30% |
| 202 | 48% | 5.93 | 0.49 | 2.21 | 35% |
| 422 | 52% | — | 0.082 | — | 51% |
| 489 | 54% | 3.29 | 0.038 | 3.67 | 56% |
| 761 | 83% | — | 0.0002 | — | 73% |
| 1,023 | 100% | 0.0094 | 1.9 × 10⁻⁶ | 6.12 | 86% |
| 2,475 | 100% | 1.9 × 10⁻⁶ | 2.2 × 10⁻⁸ | 5.77 | 97% |

Between steps 130 and 489 held-out accuracy moves from 45% to 54%. Over the same steps restricted loss falls by a factor of 17. The clock is being built and nothing in the accuracy curve shows it.

Excluded loss rises from 2.2 to 6.1 while training loss keeps falling. The model is fitting its training data better while the non-clock part of it is getting worse at the same job: the training fit is moving from memorisation onto the clock.

The sum of squared weights is 2,928 when the model has just memorised and 787 at the end. The embedding's key-frequency share lags behind the logit measure, reaching 50% only at step 1,023 and 88% at the end; the embedding continues to be cleaned up well after held-out accuracy is perfect.

### 4.8 Seeds

Five runs differing in initialisation and in which pairs are held out.

![Held-out accuracy for five seeds](results/figures/fig7_seeds.png)

| Run | Memorised | Generalised | Delay | Key frequencies | Share of embedding | Logit variance from clock | Clean neurons |
|---|---:|---:|---:|---|---:|---:|---:|
| main | 125 | 975 | 7.8× | 4, 15, 16, 22 | 88.4% | 97.5% | 62.7% |
| seed1 | 125 | 975 | 7.8× | 4, 5, 6, 12, 28, 31 | 91.5% | 90.2% | 58.2% |
| seed2 | 125 | 975 | 7.8× | 2, 8, 19, 33 | 82.3% | 96.8% | 66.0% |
| seed3 | 125 | 1,100 | 8.8× | 12, 17, 18, 27, 31 | 84.1% | 97.6% | 59.2% |
| seed4 | 125 | 1,650 | 13.2× | 1, 12, 17, 25, 31 | 91.1% | 96.6% | 45.1% |

| Quantity | Mean | 95% interval | Range |
|---|---:|---:|---:|
| Step at which it generalised | 1,135 | 975–1,405 | 975–1,650 |
| Delay ratio | 9.1× | 7.8–11.2 | 7.8–13.2 |
| Number of key frequencies | 4.8 | 4.2–5.4 | 4–6 |
| Key-frequency share of embedding | 87.5% | 84.2–90.6 | 82.3–91.5 |
| Logit variance from clock | 95.7% | 93.0–97.4 | 90.2–97.6 |
| Clean neurons | 58.2% | 51.4–63.4 | 45.1–66.0 |

Intervals are bootstrap intervals for the mean over five runs, so they are wide and should be read as rough.

All five generalise and all five end with the same kind of solution. The frequencies differ in every run. Nothing about the task prefers one frequency to another; the choice is made by the initialisation.

### 4.9 Weight decay and training-set size

Each sweep changes one setting from the baseline.

![Sweeps over weight decay and training fraction](results/figures/fig6_sweeps.png)

**Weight decay.**

| Weight decay | Memorised | Generalised | Delay | Final held-out accuracy | Final sum of squared weights |
|---:|---:|---:|---:|---:|---:|
| 0 | 100 | never | — | 48.7% | 4,064 |
| 0.1 | 100 | never | — | 61.5% | 2,306 |
| 0.3 | 100 | 4,100 | 41× | 99.9% | 1,172 |
| 1.0 | 125 | 975 | 7.8× | 100% | 787 |
| 3.0 | 125 | 425 | 3.4× | 100% | 700 |

"Never" means not within 6,000 steps. Memorisation takes about the same time at every setting. Generalisation time falls steeply as weight decay rises, and the final weight norm falls with it. This is consistent with the account in §2, in which weight decay is the pressure that moves the model off the memorised solution. With no weight decay the model sits at 48.7%, the symmetry plateau from §4.1, for the whole run.

**Training-set size.**

| Fraction of pairs | Memorised | Generalised | Delay | Final held-out accuracy |
|---:|---:|---:|---:|---:|
| 0.3 | 100 | never | — | 39.0% |
| 0.4 | 125 | 2,425 | 19.4× | 100% |
| 0.5 | 125 | 975 | 7.8× | 100% |
| 0.6 | 125 | 700 | 5.6× | 100% |
| 0.8 | 100 | 450 | 4.5× | 100% |

Less data means a longer wait, and the relationship is steep near the bottom: going from 50% to 40% of the data multiplies the wait by 2.5. Each of these rows is a single run, so the exact steps should not be over-read.

### 4.10 Other operations

The account makes a prediction. The trigonometric trick works for any cyclic group, so a model trained on a different cyclic-group operation should use the Fourier basis *of that group*.

Multiplication of non-zero residues mod 67 is a cyclic group of order 66. It is addition in disguise: if `g` is a primitive root, `gⁱ · gʲ = gⁱ⁺ʲ`. A multiplication model should therefore look unstructured when its tokens are listed as 1, 2, 3, … and sparse when they are listed as `g⁰, g¹, g², …`.

![Multiplication model in two bases](results/figures/fig8_multiplication.png)

| Operation | Token order | Generalised | Held-out accuracy | Top-5 share | Gini | Logit variance from clock |
|---|---|---:|---:|---:|---:|---:|
| `a + b` | ordinary | 975 | 100% | 90.0% | 0.821 | 97.5% |
| `a · b` | ordinary | 1,600 | 100% | 16.4% | 0.028 | — |
| `a · b` | discrete log | 1,600 | 100% | 91.9% | 0.839 | 98.7% |
| `a² + ab + b²` | ordinary | never | 49.6% | 19.0% | 0.083 | — |
| `a − b` | ordinary | never | 78.3% | 57.7% | 0.640 | 56.8% |

**Multiplication** confirms the prediction. The same weights give a Gini of 0.028 in one ordering and 0.839 in the other. In the discrete-log basis five frequencies (8, 10, 27, 28, 33) hold 91.9% of the norm, five clock terms explain 98.7% of the logit variance, and 59.2% of neurons are clean. The model found the group structure without being told there was one.

**The control** `a² + ab + b² mod 67` is not a group operation. The model memorises it and stays at 49.6% held-out accuracy, with a flat spectrum. The 49.6% is the symmetry plateau again: this operation is commutative.

**Subtraction** did not generalise within 6,000 steps and finished at 78.3%. Its embedding is partly structured (Gini 0.64, nine frequencies above 5%) and a clock formula explains 56.8% of its logits, so it looks like a run caught in the middle of the transition. Subtraction is not commutative, so the model cannot discard input order the way the addition model does, and it gets no free examples from symmetry. Whether it would finish with more steps, more data or a different seed was not tested.

### 4.11 A sparse autoencoder does not recover the structure

Sections 4.2–4.4 worked because the right basis was known in advance. Sparse autoencoders are the standard tool for finding a basis when it is not. The question here is whether one would have found the Fourier structure unaided.

An autoencoder with 256 features and an L1 penalty was trained on the 512-dimensional MLP activations over all 4,489 inputs.

| | Neurons | Autoencoder, L1 = 0.03 | Autoencoder, L1 = 0.1 |
|---|---:|---:|---:|
| Variance reconstructed | — | 98.0% | 93.7% |
| Features active per input | — | 46.8 | 22.1 |
| Live features | 512 | 256 | 229 |
| Single-frequency units (≥ 85%) | 62.7% | 0% | 0% |
| Median share at best frequency | 91.8% | 18.3% | 12.4% |
| Median share inside the key-frequency subspace | 95.5% | 51.5% | 39.1% |
| Median sum-dependence | 12.0% | 13.2% | 9.9% |

The autoencoder reconstructs the activations well and its features are less interpretable than the neurons it was trained on. No feature is single-frequency. About half of a typical feature's variance lies outside the subspace the neurons live in.

A plausible reason: a sparsity penalty rewards features that are active on few inputs. A cosine over the input grid is active on half of them. The neurons are already aligned with the model's own basis, and that basis is dense, so a method that searches for sparse features moves away from it. This is one small model and two penalty settings, trained for 400 steps each; it shows that sparse features and mechanistically meaningful features can come apart, not that they generally do.

---

## 5. What did not work

Kept here because the failed attempts shaped the final design. The full log is in [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

- **p = 59 with 30% of the data** did not generalise in 6,000 steps. The first prototype used these settings and produced a model that only memorised. The fix was more data, not more steps.
- **Grokking time is not reproducible across thread counts.** The same seed generalised at different steps depending on how many CPU threads PyTorch used, because floating-point summation order changes and training near the transition is sensitive to it. Every run and every test now uses one thread.
- **The first test fixture was flaky.** A small model for the test suite generalised on some runs and not others. It now uses 90% of the data and weight decay 2.0, where the outcome is stable, and the thresholds in tests that depend on it are deliberately loose.
- **A probe for one input** was expected to score near 1 after attention. It scored 0.48. That was a wrong expectation, not a bug: the model keeps `cos(wa) + cos(wb)` and discards the difference. The probe suite was extended with the symmetric target, which scores 0.99.
- **The sparse-autoencoder test** was first written to assert that features are single-frequency. It failed for every setting tried. The assertion was wrong, the result became §4.11, and two weaker measures (key-subspace share and sum-dependence) were added to describe what the features are instead.
- **Subtraction** was expected to behave like addition. It did not finish (§4.10).
- **The explorer's first headline** claimed that half of the embedding norm was in the key frequencies well before generalisation. The data says that happens at step 1,023, after generalisation. The headline now uses the logit measure, which does lead.

---

## 6. Limitations

- **One small model on one family of toy tasks.** Nothing here shows that the method scales to larger models or to tasks without known algebraic structure. The analysis depends on knowing the right basis in advance.
- **Small modulus.** `p = 67` rather than the 113 used by Nanda et al., with more of the table in the training set. The delay between memorising and generalising is correspondingly shorter (roughly 8× here, against hundreds of times in the original).
- **Few seeds.** Five for the baseline, one for every sweep setting and every other operation. The sweep tables show single runs. The seed-to-seed spread in §4.8 (975 to 1,650 steps) is a guide to how far to trust them.
- **25-step resolution** on memorisation and generalisation times.
- **Step budget.** "Never" always means "not within 6,000 steps".
- **The clock account is 97.5% of the logit variance, not 100%.** The remainder was not analysed. Neither was the 0.36 probe score after attention (§4.5), nor the 37% of neurons that are not single-frequency.
- **The attention layer is described, not reverse-engineered.** The measurements show that heads attend evenly to both inputs and that no single head is essential. How the query-key and output-value circuits produce that is not worked out.
- **Thresholds are choices.** A key frequency holds at least 5% of the norm; a clean neuron puts at least 85% on one frequency. Both follow the original paper's conventions. Other values would change the counts.
- **The sparse-autoencoder comparison is shallow**: two settings, short training, no dictionary-size sweep.

---

## 7. Reproducing

Requirements: Python 3.10 or later, PyTorch, matplotlib, pytest. No GPU.

```bash
pip install -r requirements.txt

python -m grokking all        # train 16 runs, run 10 experiments, write figures and tables
python -m grokking list       # outcomes of every run
```

`all` takes about 40 minutes on two cores. Each stage can be run alone, and training is cached per run:

```bash
python -m grokking train                        # all 16 runs
python -m grokking train --only seeds           # one sweep
python -m grokking analyze                      # all ten experiments (72 s)
python -m grokking analyze --only sae probes    # some of them
python -m grokking report                       # figures, tables.md, summary.json, explorer data
```

**Checking the published numbers without training.** The baseline model's weights are committed (`results/main_model.pt`, 863 KB). This re-derives the headline measurements from them and compares with `results/summary.json`:

```bash
python scripts/inspect_model.py
```

```
ok  key_frequencies                    [4, 15, 16, 22]
ok  key_share                          0.8837
ok  test_accuracy                      1.0000
ok  logit_variance_explained           0.9749
ok  clean_neuron_fraction              0.6270
ok  accuracy_without_key_frequencies   0.0147
```

**Expect small differences if you retrain.** Runs are seeded and single-threaded, but results across machines, BLAS builds and PyTorch versions are not bit-identical, and training near the transition amplifies small differences. The step at which a run generalises may move, and a different set of key frequencies may be chosen. The qualitative results should not change. More detail is in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

**Docker.** `docker build -t grokking . && docker run --rm -v "$PWD/results:/work/results" grokking`. The Dockerfile was written for this repository and has not been built; the environment it was developed in has no Docker daemon.

---

## 8. Repository layout

```
grokking/
  tasks.py            modular-arithmetic datasets and train/held-out splits
  hooks.py            hook points: cache or overwrite any activation in a forward pass
  model.py            one-layer transformer with a hook on every intermediate value
  train.py            full-batch training, snapshots, memorise/generalise detection
  registry.py         the 16 runs, grouped into sweeps that each vary one setting
  runner.py           parallel, cached execution of the registry
  store.py            SQLite store for runs and measurements
  fourier.py          Fourier bases on cyclic groups, 2-D transforms, discrete logs
  views.py            a group-structured view of the token set (additive or discrete-log)
  spectrum.py         embedding spectrum, key frequencies, Gini
  neurons.py          per-neuron frequency attribution, key-subspace share, sum-dependence
  logits.py           clock directions and projection of logits onto them
  algorithm.py        the closed-form clock model and its fidelity to the network
  progress.py         restricted and excluded loss over training snapshots
  interventions.py    frequency ablations, head mean-ablation, activation patching
  probes.py           ridge probes for input, symmetric and sum targets
  sae.py              sparse autoencoder and analysis of its features
  stats.py            bootstrap confidence intervals
  experiments/        the ten experiments, E1–E10
  report/             figures, tables and explorer export
  cli.py              python -m grokking {train,analyze,report,all,list}
tests/                67 tests
scripts/
  inspect_model.py    re-derive headline numbers from the shipped weights
explorer/             TypeScript page for scrubbing through training
results/
  figures/            the nine figures in this README
  tables.md           every table, generated
  summary.json        every measurement, machine-readable
  results.sqlite      the same, queryable
  main_model.pt       baseline model weights
docs/
  METHODS.md          definitions and derivations for every measurement
  EXPERIMENT_LOG.md   what was tried, in order, including what failed
  REPRODUCING.md      determinism, timings, how to add a run or an experiment
```

---

## 9. The library

The analysis code is usable on its own. A short tour:

**Cache every activation in a forward pass.**

```python
from grokking.train import Run

run = Run.load("runs/main")
model = run.model()                      # or run.model(epoch=489) for a snapshot
logits, cache = model.run_with_cache(run.dataset().inputs)
cache["hook_mlp_post"].shape             # [4489, 512]
```

**Intervene on one.**

```python
def zero_head_two(value, name):
    value[:, 2] = 0
    return value

logits = model.run_with_hooks(inputs, hooks=[("hook_head_out", zero_head_two)])
```

**Find the key frequencies and test the clock formula.**

```python
from grokking.views import view_for, logit_grid
from grokking.spectrum import spectrum_summary
from grokking.algorithm import fidelity

view = view_for("add", 67)
keys = spectrum_summary(model.W_E.detach(), view)["key_frequencies"]     # [16, 22, 4, 15]
fidelity(logit_grid(model, view), view, keys)["variance_explained"]      # 0.975
```

**Analyse a multiplication model in the right basis.**

```python
view = view_for("mul", 67)               # tokens reordered by discrete log; group order 66
```

Every analysis function takes a view, so nothing downstream needs to know which operation the model was trained on.

**Query results.**

```python
from grokking.store import Store

store = Store("results/results.sqlite")
store.get("interventions", "main", "frequencies")["remove_all_key"]["acc"]   # 0.0147
store.query("SELECT run, value FROM measurements WHERE experiment = 'seeds' AND key = 'grok_epoch'")
```

**Design decisions** worth knowing about:

- *One variable per sweep.* Each group in `registry.py` differs from the baseline in exactly one setting, and the baseline is included in every sweep's table.
- *Experiments write to a store and figures read from it.* No figure computes anything. Re-drawing a plot never re-runs an experiment, and a number in a table cannot differ from the number in a figure.
- *Cached training refuses stale configs.* If a run directory exists with a different configuration, the runner raises an error; it does not reuse it and does not overwrite it.
- *Float64 for analysis.* Losses fall to 10⁻⁸; float32 cross-entropy bottoms out near 10⁻⁷ and would flatten the curves in §4.7.

Derivations and exact definitions are in [`docs/METHODS.md`](docs/METHODS.md).

---

## 10. Interactive explorer

A single page that plots the loss curves beside the embedding spectrum, with a slider over the 60 training snapshots. Dragging it through the plateau shows four bars rising out of a flat spectrum while the held-out curve barely moves.

```bash
make explorer        # builds, copies results/explorer_data.json, serves on http://localhost:8000
```

Written in TypeScript with no runtime dependencies. All numbers are read from the exported JSON; the page computes only layout. The pure functions it uses (phase classification, Gini, scales, data validation) are tested under Node.

---

## 11. Testing

```bash
make test             # 67 Python tests, about one minute
make explorer-test    # 10 TypeScript tests
make lint             # pyflakes
```

The Python suite trains a small model (`p = 31`) once per session and checks the analysis on it, then runs the whole pipeline end to end on miniature versions of all five sweeps. Analysis functions are also tested on synthetic inputs with known answers: a hand-built embedding with two frequencies must report those two; a logit tensor built from two clocks must be attributed to them exactly; removing a set of frequencies from an embedding must leave every other frequency untouched; a function of `a + b` must score 1.0 on sum-dependence and a function of `a` alone must score 0.

Two tests tie the committed artefacts together: the shipped weights must reproduce the published measurements to four decimal places, and every figure in `results/figures/` must appear in this README.

Continuous integration (`.github/workflows/ci.yml`) runs lint and both suites on every push.

---

## 12. References

- Power, Burda, Edwards, Babuschkin, Misra. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* 2022. [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
- Nanda, Chan, Lieberum, Smith, Steinhardt. *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR 2023. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- Zhong, Liu, Tegmark, Andreas. *The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks.* NeurIPS 2023. [arXiv:2306.17844](https://arxiv.org/abs/2306.17844)
- Chughtai, Chan, Nanda. *A Toy Model of Universality: Reverse Engineering How Networks Learn Group Operations.* ICML 2023. [arXiv:2302.03025](https://arxiv.org/abs/2302.03025)
- Bricken et al. *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning.* 2023.
- Elhage et al. *A Mathematical Framework for Transformer Circuits.* 2021.

The hook interface follows the conventions of Neel Nanda's TransformerLens; no code from it is used.

## Licence

MIT. See [LICENSE](LICENSE).

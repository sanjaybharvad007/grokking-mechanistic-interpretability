# Experiment log

What was tried, in the order it was tried, including what failed. The README reports the final state; this file reports how it got there.

## 1. Getting the phenomenon to appear on a CPU

**Goal.** Reproduce delayed generalisation with a budget of a few minutes per run on two cores.

| Attempt | p | Train fraction | Outcome in 6,000 steps |
|---|---:|---:|---|
| 1 | 59 | 0.3 | Memorised. Did not generalise. |
| 2 | 67 | 0.5 | Generalised between steps 1,000 and 2,500 depending on thread count. |

Attempt 1 followed the 30% fraction of the original paper. At small `p` the table is small, 30% of it is not many examples, and the wait grows steeply as data shrinks (README §4.9 later put numbers on this). Attempt 2 became the baseline.

**Decision.** `p = 67`, fraction 0.5, weight decay 1.0, stop 1,500 steps after generalising.

## 2. Non-determinism

Running the baseline twice with the same seed gave different generalisation steps. The cause was the number of CPU threads: with more than one thread, the order of floating-point additions inside matrix products is not fixed, and trajectories diverge near the transition.

**Decision.** `torch.set_num_threads(1)` in the trainer's worker, in the analysis entry point and in the test fixtures. Parallelism comes from running two runs in two processes. With one thread, the same seed gives the same history on the same machine; this is tested (`test_runs_are_reproducible_and_seeds_matter`).

## 3. A test fixture that generalises reliably

The test suite needs one small generalised model. The first fixture (`p = 31`, fraction 0.5) generalised in some sessions and not others.

**Decision.** Fraction 0.9, weight decay 2.0, generalisation threshold 0.95, single thread. Thresholds in tests that use it are loose (key share above 0.6, clean neurons above 0.4) because a 31-token model is a noisier specimen than the 67-token one.

## 4. Mechanism on the baseline

Spectrum, neuron attribution and logit attribution all behaved as the original paper describes on the first run. Four key frequencies, 88% of embedding norm, 63% clean neurons, 97.5% of logit variance.

One surprise: the closed-form model's held-out loss (2.2 × 10⁻⁸) is lower than the network's (1.9 × 10⁻⁶). The part of the logits the formula does not capture is noise from the network's point of view.

## 5. Probes

**Expectation.** After attention, each input's cosine should be linearly readable (R² near 1).

**Result.** R² = 0.48.

**Explanation.** The heads attend equally to both number tokens, so the `=` position receives an average of the two. From an average, `cos(wa) + cos(wb)` is recoverable and `cos(wa)` alone is not. A probe for the symmetric target was added and scores 0.99.

A second surprise is still open: the wave of the sum is already at R² = 0.36 after attention, before the MLP. On the untrained model it is −0.05.

## 6. Sparse autoencoder

**Expectation.** Features would be single-frequency, like the neurons, perhaps more so.

| Features | L1 | Steps | Variance explained | Active per input | Clean features |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.03 | 800 | 98.5% | 36.6 | 0% |
| 256 | 0.1 | 800 | 93.6% | 17.5 | 0% |
| 256 | 0.3 | 800 | 49.1% | 4.5 | 0% |
| 128 | 0.1 | 400 | 91.5% | 17.2 | 0% |

These are exploratory runs made before the pipeline existed. The published table in README §4.11 comes from the pipeline (256 features, L1 0.03 and 0.1, 400 steps) and differs slightly.

The test asserting clean features failed at every setting. The assertion was removed. To describe what the features are instead, two weaker measures were written (key-subspace share, sum-dependence) and tested on functions with known answers. The features score lower than the neurons on the first and about the same on the second.

Applying sum-dependence to each layer of the network, not only to the autoencoder, produced the table in README §4.5, which was not planned.

## 7. The full sweep

Sixteen runs, 79 CPU-minutes.

- All five seeds generalised, each with different key frequencies.
- Weight decay 0 and 0.1 did not generalise; 0.3 took 4,100 steps.
- Fraction 0.3 did not generalise, matching attempt 1 above.
- Multiplication generalised and was sparse only in the discrete-log basis, as predicted.
- The non-group control memorised and stayed at 50%.
- **Subtraction did not generalise** (78% at 6,000 steps). This was not predicted. No follow-up run was made.

## 8. Explorer headline

The first headline read: half of the embedding norm is in the key frequencies long before generalisation. Checking it against the snapshots showed the embedding reaches 50% at step 1,023, after generalisation at 975. The logit measure does lead (50% at step 422), and the headline was rewritten to use it. The embedding lagging the logits is now noted in README §4.7.

## Not done

- More seeds per sweep setting.
- Longer or larger-data runs for subtraction.
- `p = 113` at the original paper's settings.
- Reverse-engineering the attention circuit.
- A dictionary-size and training-length sweep for the autoencoder.
- Analysing the 37% of neurons that are not single-frequency and the 2.5% of logit variance outside the clock.

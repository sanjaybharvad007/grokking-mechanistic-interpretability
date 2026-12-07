# Methods

Exact definitions of every quantity reported in the README, with the module that computes it.

Notation: `n` is the order of the group (67 for addition, 66 for multiplication), `w_k = 2πk/n`, and frequencies run over `k = 1 … ⌊n/2⌋` (33 in both cases).

## 1. Model

For input tokens `(a, b, =)` at positions 0, 1, 2:

```
x_i      = W_E[token_i] + W_pos[i]                         residual stream, [3, d]
A_h      = softmax(x_2 W_Q[h]ᵀ · (x W_K[h]ᵀ)ᵀ / √d_h)      attention from "=" to all three positions
head_h   = W_O[h] · Σ_i A_h[i] · W_V[h] x_i
mid      = x_2 + Σ_h head_h
neurons  = ReLU(W_in · mid + b_in)
post     = mid + W_out · neurons + b_out
logits   = W_U · post
```

Only the `=` position is computed after the embedding, since only its output is used. There is no layer norm, so every arrow above is linear except the softmax and the ReLU. (`grokking/model.py`)

## 2. Fourier basis on a cyclic group

The real Fourier basis on `Z_n` is the orthonormal set

```
1/√n,   √(2/n)·cos(w_k x),   √(2/n)·sin(w_k x)      for k = 1 … ⌊(n−1)/2⌋
```

plus, for even `n`, the alternating vector `(−1)^x/√n` at the Nyquist frequency `k = n/2`. A cosine and sine at the same `k` are grouped as one frequency. (`grokking/fourier.py`)

**Spectrum of the embedding.** Let `F` be the `n × n` basis matrix and `E` the `n × d` matrix of token embeddings, with rows in group order. The power at frequency `k` is the squared Frobenius norm of the rows of `F·E` belonging to `k`. Shares are taken over non-constant frequencies only. (`grokking/spectrum.py`)

**Key frequencies** are those holding at least 5% of the non-constant power.

**Gini coefficient** of the shares: 0 if every frequency holds the same power, approaching 1 if one holds all of it.

## 3. Views

Every analysis runs on a *view*: an ordering of tokens that makes the operation look like addition on `Z_n`.

| Operation | View | n | Token order | Target |
|---|---|---:|---|---|
| `a + b` | additive | p | 0, 1, …, p−1 | `i + j` |
| `a − b` | additive | p | 0, 1, …, p−1 | `i − j` |
| `a · b` | discrete log | p−1 | g⁰, g¹, …, g^(p−2) | `i + j` |
| any | additive | p | 0, 1, …, p−1 | as defined |

`g` is the smallest primitive root mod `p` (2 for `p = 67`). Zero is not in the multiplicative group and is left out of the discrete-log view. (`grokking/views.py`)

## 4. Neuron frequency attribution

A neuron's activation over all inputs is an `n × n` grid `N[a, b]`. Its two-dimensional transform is `F · N · Fᵀ`. Each coefficient is indexed by a row frequency and a column frequency. The power attributed to frequency `k` is the sum of squared coefficients where both indices are `k` or one is `k` and the other is the constant; the constant-constant term is excluded. A neuron's share at `k` is that power divided by its total non-constant power. (`grokking/neurons.py`)

- **Clean neuron**: best share ≥ 0.85.
- **Key-subspace share**: power where *both* indices lie in the key set or the constant, divided by total non-constant power. This is weaker than single-frequency: a product of two different key frequencies scores 1.
- **Sum-dependence**: `Var(E[N | a ± b]) / Var(N)`. Average the grid along each diagonal of constant `a + b` (or `a − b`), and compare the variance of those averages with the variance of the grid.

## 5. Clock directions and attribution

The *clock direction* for frequency `k` is the tensor

```
u_k[a, b, c] = cos(w_k (a ± b − c))
```

normalised to unit norm over all `n³` entries. Clock directions at different frequencies are orthogonal, and each is orthogonal to anything constant in `c`.

Logits are first centred over `c` for each input; this changes no prediction and no loss. The coefficient of frequency `k` is the inner product of the centred logits with `u_k`, and the variance it explains is that coefficient squared over the squared norm of the centred logits. Because the directions are orthonormal, shares add. (`grokking/logits.py`)

## 6. The closed-form model

`logit(a, b, c) = Σ_k A_k u_k[a, b, c]` over the key frequencies, with `A_k` the coefficients from §5. Its *fidelity* to the network is reported as:

- variance of the network's centred logits it explains;
- fraction of all inputs on which the two predict the same answer;
- its own held-out loss, next to the network's.

(`grokking/algorithm.py`)

## 7. Progress measures

Computed at every snapshot, with the key frequencies fixed to those of the final model.

- **Restricted loss**: cross-entropy over all `n²` inputs when the logits are replaced by their projection onto the key clock directions.
- **Excluded loss**: cross-entropy over *training* inputs when that projection is subtracted from the logits.

Restricted loss tracks the quality of the generalising circuit by itself. Excluded loss tracks how well the rest of the network fits the training data. (`grokking/progress.py`)

Using the final model's frequencies to analyse earlier snapshots is hindsight. It answers "when did the circuit that eventually won appear", not "what was the model doing at step t".

## 8. Interventions

**Frequency ablation.** Project the chosen frequencies out of the token rows of `W_E` (`E ← E − Fᵀ_S F_S E` for the basis rows `S`), leave every other parameter alone, and evaluate on held-out inputs. The control removes the same number of randomly chosen non-key frequencies, repeated 20 times.

**Head mean-ablation.** Replace one head's contribution to the residual stream with its mean over all inputs. This removes the information the head carries about the specific input while keeping its average effect, which zero-ablation would not.

**Activation patching.** Run on a clean and a corrupted input; copy one activation from the clean run into the corrupted run; measure how much of the clean output is restored. Implemented and tested; not used for a headline result.

(`grokking/interventions.py`)

## 9. Probes

Ridge regression (penalty 10⁻³ × the number of training pairs, on standardised features) from an activation to a target, fitted on training pairs, scored by R² on held-out pairs. Targets, each as a cosine and a sine at one frequency:

| Target | Formula | Linear in the embeddings? |
|---|---|---|
| input | `cos(w a)` | yes |
| symmetric | `cos(w a) + cos(w b)` | yes |
| sum | `cos(w (a + b))` | no: needs `cos(wa)cos(wb) − sin(wa)sin(wb)` |

The reported score for a frequency is the mean R² of its cosine and sine targets. (`grokking/probes.py`)

## 10. Sparse autoencoder

```
f = ReLU(W_enc (x − b_dec) + b_enc)        x̂ = W_dec f + b_dec
loss = mean ‖x − x̂‖² + λ · mean Σ_j f_j
```

Inputs are divided by their mean vector norm. Decoder columns are renormalised to unit length after every step, so the penalty cannot be avoided by shrinking features and growing the decoder. The encoder starts as the decoder's transpose. Trained full-batch with Adam for 400 steps. Features are analysed with the same functions as neurons (§4). (`grokking/sae.py`)

## 11. Statistics

Seed-level quantities are summarised by the mean and a percentile bootstrap interval (10,000 resamples, 95%). With five runs these intervals are coarse. Sweep settings other than the baseline have one run each and no interval. (`grokking/stats.py`)

## 12. Timing definitions

`first_sustained(values, threshold, patience=3)`: the first evaluation at which the value is at or above the threshold and remains so for the next two evaluations. Applied to training accuracy it gives the memorisation step, to held-out accuracy the generalisation step. Evaluations are 25 steps apart. (`grokking/train.py`)

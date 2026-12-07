"""Experiments about *what* the generalising model computes."""
from __future__ import annotations

from pathlib import Path

import torch

from grokking.algorithm import fidelity
from grokking.experiments.common import keys_of, load, natural_view
from grokking.interventions import frequency_ablations, head_ablations
from grokking.logits import clock_attribution
from grokking.neurons import key_span_shares, neuron_summary, sum_dependence
from grokking.probes import probe_sum
from grokking.progress import phases, progress_measures, view_train_mask
from grokking.sae import feature_frequencies, train_sae
from grokking.spectrum import spectrum_summary
from grokking.store import Store
from grokking.views import activation_grid, logit_grid

MAIN = "main"


def _weighted_sum_dependence(grid: torch.Tensor, sign_b: int) -> float:
    """Sum-dependence averaged over units, weighted by each unit's variance."""
    dependence = sum_dependence(grid, sign_b)
    variance = grid.reshape(-1, grid.shape[-1]).double().var(dim=0)
    return float((dependence * variance).sum() / variance.sum())


def mechanism(store: Store, runs_dir: Path) -> None:
    """E5. Embedding spectrum, neuron frequencies, logit form and closed-form fidelity of the baseline model."""
    run = load(store, runs_dir, MAIN)
    view = natural_view(run)
    model, initial = run.model(), run.model(0)
    trained = spectrum_summary(model.W_E.detach(), view)
    untrained = spectrum_summary(initial.W_E.detach(), view)
    keys = trained["key_frequencies"]
    store.put_many("mechanism", MAIN, {
        "spectrum": trained["spectrum"], "initial_spectrum": untrained["spectrum"],
        "key_frequencies": keys, "key_share": trained["key_share"], "top5_share": trained["top5_share"],
        "uniform_top5_share": trained["uniform_top5_share"], "gini": trained["gini"], "initial_gini": untrained["gini"],
        "initial_top5_share": untrained["top5_share"],
    })

    grid = activation_grid(model, view, "hook_mlp_post")
    neurons = neuron_summary(grid, keys)
    initial_neurons = neuron_summary(activation_grid(initial, view, "hook_mlp_post"), keys)
    store.put_many("mechanism", MAIN, {
        "neurons": neurons, "initial_clean_neuron_fraction": initial_neurons["clean_fraction"],
        "neuron_key_span_median": float(key_span_shares(grid, keys).median()),
        "neuron_sum_dependence_median": float(sum_dependence(grid, view.sign_b).median()),
    })
    # how much of each layer's activity is a function of the answer alone?
    store.put("mechanism", MAIN, "sum_dependence_by_layer", detail={
        hook: _weighted_sum_dependence(activation_grid(model, view, hook), view.sign_b)
        for hook in ("hook_resid_mid", "hook_mlp_post", "hook_mlp_out", "hook_resid_post", "hook_logits")})

    logits = logit_grid(model, view)
    others = [k for k in range(1, view.n // 2 + 1) if k not in keys]
    store.put_many("mechanism", MAIN, {
        "clock_attribution": clock_attribution(logits, view, keys),
        "non_key_explained": clock_attribution(logits, view, others)["total_explained"],
        "initial_clock_explained": clock_attribution(logit_grid(initial, view), view, keys)["total_explained"],
        "fidelity": fidelity(logits, view, keys, ~view_train_mask(run, view)),
    })


def progress(store: Store, runs_dir: Path) -> None:
    """E6. Progress measures at every snapshot of the baseline run."""
    run = load(store, runs_dir, MAIN)
    view = natural_view(run)
    measures = progress_measures(run, view, keys_of(run))
    store.put("progress", MAIN, "measures", detail=measures)
    store.put("progress", MAIN, "phases", detail=phases(measures, run.summary["memorise_epoch"], run.summary["grok_epoch"]))


def interventions(store: Store, runs_dir: Path) -> None:
    """E7. Are the key frequencies causally necessary and sufficient? Which heads matter?"""
    run = load(store, runs_dir, MAIN)
    view = natural_view(run)
    model = run.model()
    held_out = ~view_train_mask(run, view)
    store.put("interventions", MAIN, "frequencies", detail=frequency_ablations(model, view, keys_of(run), held_out))
    store.put("interventions", MAIN, "heads", detail=head_ablations(model, view, held_out))


def probes(store: Store, runs_dir: Path) -> None:
    """E9. Where does the sum become linearly readable?"""
    run = load(store, runs_dir, MAIN)
    view = natural_view(run)
    keys = keys_of(run)
    others = [k for k in range(1, view.n // 2 + 1) if k not in keys][: len(keys)]
    mask = view_train_mask(run, view)
    store.put("probes", MAIN, "key", detail=probe_sum(run.model(), view, keys, mask))
    store.put("probes", MAIN, "non_key", detail=probe_sum(run.model(), view, others, mask))
    store.put("probes", MAIN, "initial_key", detail=probe_sum(run.model(0), view, keys, mask))


def sae(store: Store, runs_dir: Path, settings=((256, 0.03), (256, 0.1)), steps: int = 400) -> None:
    """E10. Does a sparse autoencoder rediscover the structure without being told the basis?"""
    run = load(store, runs_dir, MAIN)
    view = natural_view(run)
    keys = keys_of(run)
    grid = activation_grid(run.model(), view, "hook_mlp_post")
    acts = grid.reshape(view.n * view.n, -1)
    results = []
    for d_hidden, l1 in settings:
        model, stats = train_sae(acts, d_hidden, l1=l1, steps=steps)
        results.append({**stats, **feature_frequencies(model, acts, view.n, keys, stats["activation_scale"],
                                                       sign_b=view.sign_b)})
    store.put("sae", MAIN, "settings", detail=results)
    neurons = neuron_summary(grid, keys)
    store.put("sae", MAIN, "neuron_reference", detail={
        "clean_fraction": neurons["clean_fraction"], "median_best_share": neurons["median_best_share"],
        "median_key_span_share": float(key_span_shares(grid, keys).median()),
        "median_sum_dependence": float(sum_dependence(grid, view.sign_b).median())})

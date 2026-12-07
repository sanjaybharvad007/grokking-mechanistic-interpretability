"""Figures for the paper. Every figure is drawn from the results store and the run directories."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from grokking.store import Store  # noqa: E402
from grokking.train import Run  # noqa: E402

MAIN = "main"
RED, BLUE, GREY, GREEN, ORANGE = "#c0392b", "#2c5aa0", "#8a8f98", "#2e8b57", "#d9822b"


def _save(fig, out: Path, name: str) -> str:
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    return name


def _mark_phases(ax, summary: dict) -> None:
    for key, label in (("memorise_epoch", "memorised"), ("grok_epoch", "generalised")):
        if summary.get(key) is not None:
            ax.axvline(summary[key], color=GREY, linestyle=":", linewidth=1)
            ax.text(summary[key], 0.98, f" {label}", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=GREY)


def grokking_curve(store: Store, runs_dir: Path, out: Path) -> str:
    run = Run.load(runs_dir / MAIN)
    h = run.history
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(h["epoch"], h["train_loss"], color=BLUE, label="train")
    a.plot(h["epoch"], h["test_loss"], color=RED, label="test")
    a.set(yscale="log", xlabel="training step", ylabel="loss", title="Loss: memorise first, generalise much later")
    b.plot(h["epoch"], h["train_acc"], color=BLUE, label="train")
    b.plot(h["epoch"], h["test_acc"], color=RED, label="test")
    b.set(xlabel="training step", ylabel="accuracy", title="Accuracy")
    for ax in (a, b):
        _mark_phases(ax, run.summary)
        ax.grid(alpha=0.3)
        ax.legend(loc="center right")
    return _save(fig, out, "fig1_grokking_curve.png")


def spectrum(store: Store, runs_dir: Path, out: Path) -> str:
    m = store.experiment("mechanism", MAIN)
    ks = range(1, len(m["spectrum"]))
    norm = lambda s: [v / sum(s[1:]) for v in s[1:]]  # noqa: E731
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar([k - 0.2 for k in ks], norm(m["initial_spectrum"]), width=0.4, color=GREY, label="at initialisation")
    ax.bar([k + 0.2 for k in ks], norm(m["spectrum"]), width=0.4, color=BLUE, label="after training")
    ax.set(xlabel="frequency k", ylabel="share of embedding norm",
           title=f"The embedding uses {len(m['key_frequencies'])} frequencies: {sorted(m['key_frequencies'])}")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    return _save(fig, out, "fig2_embedding_spectrum.png")


def neurons(store: Store, runs_dir: Path, out: Path) -> str:
    n = store.experiment("mechanism", MAIN)["neurons"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    a.hist(n["best_share"], bins=40, color=BLUE)
    a.axvline(n["clean_threshold"], color=RED, linestyle="--", label=f"threshold {n['clean_threshold']}")
    a.set(xlabel="share of a neuron's variance at its best single frequency", ylabel="neurons",
          title="Most neurons are single-frequency")
    a.legend()
    freqs = sorted(n["neurons_per_frequency"], key=int)
    b.bar(freqs, [n["neurons_per_frequency"][f] for f in freqs], color=BLUE)
    b.set(xlabel="frequency", ylabel="clean neurons", title="...and they use only the embedding's key frequencies")
    for ax in (a, b):
        ax.grid(alpha=0.3, axis="y")
    return _save(fig, out, "fig3_neuron_frequencies.png")


def progress(store: Store, runs_dir: Path, out: Path) -> str:
    measures = store.get("progress", MAIN, "measures")
    summary = store.run(MAIN)["summary"]
    epochs = [max(m["epoch"], 1) for m in measures]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for key, color, label in (("train_loss", BLUE, "train loss"), ("test_loss", RED, "test loss"),
                              ("restricted_loss", GREEN, "restricted loss (clock part only)"),
                              ("excluded_loss", ORANGE, "excluded loss (clock part removed, train)")):
        a.plot(epochs, [m[key] for m in measures], color=color, label=label, marker=".", markersize=3)
    a.set(xscale="log", yscale="log", xlabel="training step", ylabel="loss", title="The circuit forms during the plateau")
    a.legend(fontsize=8)
    b.plot(epochs, [m["key_share"] for m in measures], color=BLUE, label="embedding norm in key frequencies")
    b.plot(epochs, [m["clock_explained"] for m in measures], color=GREEN, label="logit variance explained by the clock")
    b.set(xscale="log", xlabel="training step", ylabel="fraction", ylim=(0, 1.02), title="Structure measures")
    twin = b.twinx()
    twin.plot(epochs, [m["weight_norm"] for m in measures], color=GREY, linestyle="--", label="weight norm")
    twin.set_ylabel("sum of squared weights")
    lines = b.get_lines() + twin.get_lines()
    b.legend(lines, [line.get_label() for line in lines], fontsize=8, loc="center left")
    for ax in (a, b):
        _mark_phases(ax, summary)
        ax.grid(alpha=0.3)
    return _save(fig, out, "fig4_progress_measures.png")


def interventions(store: Store, runs_dir: Path, out: Path) -> str:
    f = store.get("interventions", MAIN, "frequencies")
    control = f["remove_random_non_key"]
    bars = [("intact", f["baseline"]["acc"], GREY),
            (f"remove {control['n_frequencies']} random\nother frequencies", control["acc_mean"], GREY),
            ("keep ONLY the\nkey frequencies", f["keep_only_key"]["acc"], GREEN),
            ("remove the\nkey frequencies", f["remove_all_key"]["acc"], RED)]
    bars += [(f"remove only\nfrequency {k}", v["acc"], ORANGE) for k, v in f["remove_each_key"].items()]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars])
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
    ax.set(ylabel="held-out accuracy", ylim=(0, 1.12), title="Editing the embedding: the key frequencies are necessary and sufficient")
    for i, b in enumerate(bars):
        ax.text(i, b[1] + 0.02, f"{100 * b[1]:.0f}%", ha="center", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, out, "fig5_interventions.png")


def sweeps(store: Store, runs_dir: Path, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, experiment, xlabel, title in ((axes[0], "weight_decay", "weight decay", "weight decay"),
                                          (axes[1], "train_fraction", "fraction of pairs used for training", "training-set size")):
        rows = sorted(store.experiment(experiment).values(), key=lambda r: r["setting"])
        xs = [str(r["setting"]) for r in rows]
        grok = [r["grok_epoch"] for r in rows]
        mem = [r["memorise_epoch"] for r in rows]
        limit = max(r["epochs_run"] for r in rows)
        ax.bar(xs, [g if g is not None else limit for g in grok], color=[RED if g is None else BLUE for g in grok],
               label="step at which it generalised")
        ax.bar(xs, [m or 0 for m in mem], color=GREY, width=0.4, label="step at which it memorised")
        for i, g in enumerate(grok):
            ax.text(i, (g if g is not None else limit) * 1.01, "never" if g is None else str(int(g)), ha="center", fontsize=8)
        ax.set(xlabel=xlabel, ylabel="training step", title=f"Effect of {title}")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    return _save(fig, out, "fig6_sweeps.png")


def seeds(store: Store, runs_dir: Path, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, r in enumerate(store.runs("main") + store.runs("seeds")):
        h = Run.load(runs_dir / r["name"]).history
        keys = store.experiment("seeds", r["name"]).get("key_frequencies", [])
        ax.plot(h["epoch"], h["test_acc"], color=f"C{i}", label=f"{r['name']}: frequencies {keys}")
    ax.set(xlabel="training step", ylabel="held-out accuracy", title="Five seeds: same phenomenon, different frequencies")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    return _save(fig, out, "fig7_seeds.png")


def operations(store: Store, runs_dir: Path, out: Path) -> str:
    data = store.experiment("operations")
    mul = data.get("op_mul")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    if mul:
        for ax, key, title in ((a, "additive", "Multiplication model, ordinary token order"),
                               (b, "discrete_log", "Same model, tokens ordered by discrete log")):
            s = mul[key]["spectrum"]
            waves = [v / sum(s[1:]) for v in s[1:]]
            ax.bar(range(1, len(waves) + 1), waves, color=GREY if key == "additive" else BLUE)
            ax.set(xlabel="frequency k", ylabel="share of embedding norm",
                   title=f"{title}\ntop-5 share {100 * mul[key]['top5_share']:.0f}%")
            ax.grid(alpha=0.3, axis="y")
        top = max(max(v / sum(mul[k]["spectrum"][1:]) for v in mul[k]["spectrum"][1:]) for k in ("additive", "discrete_log"))
        a.set_ylim(0, top * 1.1)
        b.set_ylim(0, top * 1.1)
    return _save(fig, out, "fig8_multiplication.png")


def probes(store: Store, runs_dir: Path, out: Path) -> str:
    key, initial = store.get("probes", MAIN, "key"), store.get("probes", MAIN, "initial_key")
    hooks = ["hook_resid_mid", "hook_mlp_post", "hook_resid_post"]
    labels = ["after attention", "MLP neurons", "after MLP"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.27
    for i, (kind, color, label) in enumerate((("symmetric", GREY, "waves of the two inputs, added (linear)"),
                                              ("sum", BLUE, "wave of the sum a + b (needs a product)"))):
        ax.bar([x + (i - 1) * width for x in range(3)], [key[h][f"{kind}_mean"] for h in hooks], width, color=color, label=label)
    ax.bar([x + width for x in range(3)], [initial[h]["sum_mean"] for h in hooks], width, color=ORANGE,
           label="wave of the sum, untrained model")
    ax.set_xticks(range(3), labels)
    ax.set(ylabel="probe R² on held-out pairs", ylim=(-0.2, 1.45), title="The MLP is where the sum is computed")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="upper left", ncol=1)
    return _save(fig, out, "fig9_probes.png")


FIGURES = [grokking_curve, spectrum, neurons, progress, interventions, sweeps, seeds, operations, probes]

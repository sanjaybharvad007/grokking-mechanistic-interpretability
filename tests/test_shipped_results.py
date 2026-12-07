"""The model and numbers committed under results/ must agree with each other."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

pytestmark = pytest.mark.skipif(not (RESULTS / "main_model.pt").exists(), reason="results/ not generated yet")


def load_script():
    spec = importlib.util.spec_from_file_location("inspect_model", ROOT / "scripts" / "inspect_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shipped_model_reproduces_the_published_measurements():
    script = load_script()
    got, want = script.measure(), script.published()
    assert got["key_frequencies"] == want["key_frequencies"]
    for key in ("key_share", "test_accuracy", "logit_variance_explained", "clean_neuron_fraction",
                "accuracy_without_key_frequencies"):
        assert got[key] == pytest.approx(want[key], abs=1e-4), key
    assert got["test_accuracy"] == 1.0 and got["accuracy_without_key_frequencies"] < 0.05
    assert script.main() == 0


def test_every_figure_and_table_named_in_the_readme_exists():
    readme = (ROOT / "README.md").read_text()
    figures = sorted(p.name for p in (RESULTS / "figures").glob("*.png"))
    assert len(figures) == 9
    for name in figures:
        assert f"results/figures/{name}" in readme, f"{name} is not shown in the README"
    summary = json.loads((RESULTS / "summary.json").read_text())
    assert len(summary["runs"]) == 16 and len(summary["experiments"]) == 10
    for run in summary["runs"]:
        assert f"| {run} |" in (RESULTS / "tables.md").read_text()

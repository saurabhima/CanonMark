"""Paraphrase cache and plot overlay (no model needed: the paraphraser's generator is faked)."""
import subprocess
import sys
from pathlib import Path

from canonmark.paraphrase import Paraphraser

ROOT = Path(__file__).resolve().parent.parent


def test_paraphrase_cache_and_invalid_output(tmp_path):
    calls = []

    def fake_generate(self, codes):
        calls.extend(codes)
        return [None if "bad" in c else c.replace("x", "y") for c in codes]

    Paraphraser._generate_orig = Paraphraser._generate
    Paraphraser._generate = fake_generate
    try:
        cache = tmp_path / "cache.jsonl"
        p = Paraphraser("fake-model", cache, batch_size=2)
        codes = ["x = 1\n", "x = 2\n", "bad code\n", "x = 1\n", ""]
        out = p.paraphrase_many(codes, log=lambda s: None)
        assert out == ["y = 1\n", "y = 2\n", None, "y = 1\n", None]   # duplicates once, empty -> None
        assert sorted(calls) == sorted({"x = 1\n", "x = 2\n", "bad code\n"})
        calls.clear()
        p2 = Paraphraser("fake-model", cache)                          # reload: everything cached
        assert p2.paraphrase_many(codes, log=lambda s: None) == out and calls == []
        p3 = Paraphraser("other-model", cache)                         # cache is per model
        p3.paraphrase_many(["x = 1\n"], log=lambda s: None)
        assert calls == ["x = 1\n"]
    finally:
        Paraphraser._generate = Paraphraser._generate_orig


def _summary(d, rows):
    import csv
    import json
    d.mkdir(parents=True)
    fields = ["method", "delta", "n_keys", "pass@1_mean", "pass@1_sd"] + [
        f"auroc_{t}_{s}" for t in ("clean", "all_three") for s in ("mean", "sd", "ci_lo", "ci_hi")]
    with open(d / "sweep_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m, delta, p, a in rows:
            w.writerow({"method": m, "delta": delta, "n_keys": 3, "pass@1_mean": p, "pass@1_sd": 0.01,
                        **{f"auroc_{t}_{s}": v for t in ("clean", "all_three")
                           for s, v in (("mean", a), ("sd", 0.01), ("ci_lo", a - 0.03), ("ci_hi", a + 0.03))}})
    (d / "sweep_results.json").write_text(json.dumps({"unwatermarked": {"pass@1": 0.7}}))


def test_plot_overlay(tmp_path):
    _summary(tmp_path / "a", [("canonmark", 4, 0.56, 0.67), ("canonmark", 5, 0.51, 0.73),
                              ("kgw", 2, 0.60, 0.57), ("kgw", 3, 0.48, 0.61)])
    _summary(tmp_path / "b", [("canonmark", 4, 0.62, 0.63), ("canonmark", 5, 0.56, 0.69), ("kgw", 2, 0.60, 0.57)])
    out = tmp_path / "fig"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "plot_sweep.py"), "--sweep", str(tmp_path / "a"),
                        "--label", "CanonMark", "--with", f"{tmp_path / 'b'}=CanonMark + body rule",
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.with_suffix(".png").stat().st_size > 10_000 and out.with_suffix(".pdf").is_file()
    assert "warning" not in r.stdout              # 3 series: within the validated palette


def test_restore_top_level_names():
    import importlib.util
    spec = importlib.util.spec_from_file_location("pe", ROOT / "scripts" / "paraphrase_eval.py")
    pe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pe)
    orig = "def f(n):\n    return 1 if n < 2 else n * f(n - 1)\n\ndef g(x):\n    return f(x)\n"
    para = "def fact(k):\n    return 1 if k < 2 else k * fact(k - 1)\n\ndef wrapper(y):\n    return fact(y)\n"
    out, n = pe.restore_top_level_names(orig, para)
    assert n == 2 and "def f(k)" in out and "k * f(k - 1)" in out and "return f(y)" in out
    # attribute access with the same name is untouched; different numbers of definitions -> unchanged
    out, n = pe.restore_top_level_names("def f(a):\n    return a\n", "def h(a):\n    return a.h\n")
    assert n == 1 and "return a.h" in out and out.startswith("def f(")
    assert pe.restore_top_level_names("def f():\n    pass\n", "def a():\n    pass\n\ndef b():\n    pass\n")[1] == 0

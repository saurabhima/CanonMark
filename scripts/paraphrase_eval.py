"""Evaluate detection after an LLM paraphrase attack, on selected runs of a sweep.

Positives (the selected watermarked runs) and negatives (the sweep's unwatermarked
run) are both paraphrased by the same model, then scored with each run's own
detector and key. Reported per configuration (mean over keys):
  * AUROC after paraphrasing, with a 95% problem-level bootstrap CI
  * parse rate: share of paraphrases that are valid Python (others count as "attack failed",
    and the original code is scored)
  * Pass@1 after paraphrasing: did the attack keep the code working?
  * AUROC restricted to problems whose paraphrase still passes its tests (a realistic attacker
    keeps only working rewrites)
It also writes sweep files with the suffix "_paraphrase" (condition "paraphrase"), so
  python scripts/compare.py --sweep <dir> --suffix _paraphrase
gives paired comparisons after paraphrasing.

Example (GPU; Llama is gated on Hugging Face, see --paraphraser):
  python scripts/paraphrase_eval.py --sweep outputs/sweep_v2_body --runs "canonmark_d5_*" "kgw_d2_*"
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from canonmark.data import load  # noqa: E402
from canonmark.evaluation import det_metrics, key_averaged_auroc_ci, make_detector, read_jsonl  # noqa: E402
from canonmark.execution import run_many  # noqa: E402
from canonmark.paraphrase import Paraphraser  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run-name patterns, e.g. 'canonmark_d5_*' 'kgw_d2_*'")
    ap.add_argument("--dataset", default="humaneval")
    ap.add_argument("--paraphraser", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--cache", help="paraphrase cache file (default: <sweep>/paraphrase_cache.jsonl)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems (quick check)")
    ap.add_argument("--no_restore_names", action="store_true",
                    help="keep the paraphraser's renaming of top-level functions (by default the original names are "
                         "restored: renaming the entry function only breaks the API and is not a meaningful attack)")
    ap.add_argument("--no_exec", action="store_true", help="skip running tests on paraphrased code")
    return ap.parse_args()


def main():
    a = parse()
    d = Path(a.sweep)
    rundir = d / "runs"
    names = sorted({f.stem for f in rundir.glob("*.jsonl") if f.stem != "none"
                    and any(fnmatch.fnmatch(f.stem, p) for p in a.runs)})
    if not names:
        raise SystemExit(f"no run files in {rundir} match {a.runs}")
    meta = {r["run"]: r for r in csv.DictReader(open(d / "sweep_runs.csv"))} if (d / "sweep_runs.csv").is_file() else {}
    probs = {p["task_id"]: p for p in load(a.dataset)}
    neg_rows = read_jsonl(rundir / "none.jsonl")
    runs = {n: read_jsonl(rundir / f"{n}.jsonl") for n in names}
    if a.limit:
        keep = {r["task_id"] for r in neg_rows[:a.limit]}
        neg_rows = [r for r in neg_rows if r["task_id"] in keep]
        runs = {n: [r for r in rs if r["task_id"] in keep] for n, rs in runs.items()}
    print(f"runs: {', '.join(names)}")

    para = Paraphraser(a.paraphraser, a.cache or d / "paraphrase_cache.jsonl", a.batch_size, a.max_new_tokens)
    all_codes = [r["code"] for r in neg_rows] + [r["code"] for rs in runs.values() for r in rs]
    para.paraphrase_many(all_codes, log=lambda s: print(s, flush=True))

    restored = {"programs": 0, "names": 0}

    def paraphrased(rows):
        out = para.paraphrase_many([r["code"] for r in rows], log=lambda s: None)
        codes = []
        for r, p in zip(rows, out):
            if p is None:
                codes.append(r["code"])                       # failed attack: score the original
                continue
            if not a.no_restore_names:
                p, n = restore_top_level_names(r["code"], p)
                restored["programs"] += n > 0
                restored["names"] += n
            codes.append(p)
        return codes, [p is not None for p in out]

    neg_codes, neg_ok = paraphrased(neg_rows)
    neg_tasks = [r["task_id"] for r in neg_rows]
    neg_pass = {}
    if not a.no_exec:
        neg_results = run_many(neg_codes, [probs[t] for t in neg_tasks])
        neg_pass = {t: ok for t, (ok, _) in zip(neg_tasks, neg_results)}
        orig_results = run_many([r["code"] for r in neg_rows], [probs[t] for t in neg_tasks])
        failure_report([r["code"] for r in neg_rows], neg_codes, neg_ok, neg_tasks, orig_results, neg_results,
                       probs, d / "paraphrase_failures.md")
    if not a.no_restore_names:
        print(f"restored original top-level names in {restored['programs']} paraphrased negatives")
    print(f"negatives: {sum(neg_ok)}/{len(neg_ok)} paraphrased validly"
          + (f", Pass@1 after paraphrase {sum(neg_pass.values()) / len(neg_pass):.3f}" if neg_pass else ""))

    per_run, z_store, rows_csv = {}, {}, []
    for n, rows in runs.items():
        score = make_detector(rows[0]["wm"], source=str(rundir / f"{n}.jsonl"))
        pos_codes, pos_ok = paraphrased(rows)
        tasks = [r["task_id"] for r in rows]
        zp = [score(c) for c in pos_codes]
        zn = [score(c) for c in neg_codes]
        m = det_metrics(zp, zn, a.n_boot)
        # paraphrase followed by the three cheap edits (black + comment stripping + renaming)
        zp2 = [score(edited(c)) for c in pos_codes]
        zn2 = [score(edited(c)) for c in neg_codes]
        m2 = det_metrics(zp2, zn2, a.n_boot)
        res = {"parse_rate": round(sum(pos_ok) / len(pos_ok), 4), "auroc": m, "auroc_paraphrase_all_three": m2}
        if not a.no_exec:
            ran = run_many(pos_codes, [probs[t] for t in tasks])
            ok = {t: o for t, (o, _) in zip(tasks, ran)}
            res["pass@1_after_paraphrase"] = round(sum(ok.values()) / len(ok), 4)
            keep = [i for i, t in enumerate(tasks) if ok[t]]
            keep_n = [i for i, t in enumerate(neg_tasks) if neg_pass.get(t)]
            res["auroc_working_paraphrases"] = det_metrics([zp[i] for i in keep], [zn[i] for i in keep_n], a.n_boot)
        per_run[n] = res
        z_store[n] = {"paraphrase": {"pos": dict(zip(tasks, zp)), "neg_model": dict(zip(neg_tasks, zn))},
                      "paraphrase_all_three": {"pos": dict(zip(tasks, zp2)), "neg_model": dict(zip(neg_tasks, zn2))}}
        wm = rows[0]["wm"]
        mr = meta.get(n, {})
        rows_csv.append({"run": n, "method": wm["method"], "delta": wm["delta"], "key": wm["key"],
                         "pass@1": mr.get("pass@1", ""), "auroc_paraphrase": m.get("auroc")})
        print(f"{n:30s} AUROC after paraphrase {m.get('auroc')}  (+ all three edits {m2.get('auroc')})  "
              f"parse {res['parse_rate']}"
              + (f"  Pass@1 after {res['pass@1_after_paraphrase']}" if "pass@1_after_paraphrase" in res else ""),
              flush=True)

    # files for compare.py --suffix _paraphrase (Pass@1 comparisons use the original, unattacked runs)
    with open(d / "sweep_runs_paraphrase.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    (d / "sweep_z_paraphrase.json").write_text(json.dumps(z_store))
    if (d / "sweep_pass.json").is_file():
        (d / "sweep_pass_paraphrase.json").write_text((d / "sweep_pass.json").read_text())

    # summary per configuration
    groups: dict[tuple, list[str]] = {}
    for r in rows_csv:
        groups.setdefault((r["method"], float(r["delta"])), []).append(r["run"])
    lines = [f"# Detection after LLM paraphrasing ({a.paraphraser}, prompt {para_prompt_version()})", "",
             ("Original top-level function names restored after paraphrasing (the paraphraser often renamed the "
              f"entry function, which only breaks the API): {restored['programs']} programs, "
              f"{restored['names']} names." if not a.no_restore_names else
              "Paraphraser output used as is (--no_restore_names)."), "",
             f"Negatives: unwatermarked run, paraphrased the same way ({sum(neg_ok)}/{len(neg_ok)} valid"
             + (f", Pass@1 after paraphrase {sum(neg_pass.values()) / len(neg_pass):.3f}" if neg_pass else "") + ").", "",
             "| method | δ | keys | AUROC after paraphrase [95% CI] | AUROC after paraphrase + all three edits "
             "[95% CI] | parse rate | Pass@1 after paraphrase | AUROC, working paraphrases only |",
             "|---|---|---|---|---|---|---|---|"]
    summary_rows = []
    for (method, delta), ns in sorted(groups.items()):
        pt, ci = key_averaged_auroc_ci([z_store[n]["paraphrase"] for n in ns], "neg_model", a.n_boot)
        pt2, ci2 = key_averaged_auroc_ci([z_store[n]["paraphrase_all_three"] for n in ns], "neg_model", a.n_boot)
        pr = statistics.mean(per_run[n]["parse_rate"] for n in ns)
        pa = [per_run[n].get("pass@1_after_paraphrase") for n in ns]
        aw = [per_run[n].get("auroc_working_paraphrases", {}).get("auroc") for n in ns]
        pa_s = f"{statistics.mean(pa):.3f}" if all(v is not None for v in pa) else "–"
        aw_s = f"{statistics.mean(aw):.3f}" if all(v is not None for v in aw) else "–"
        ci_s = f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
        ci2_s = f" [{ci2[0]:.2f}, {ci2[1]:.2f}]" if ci2 else ""
        lines.append(f"| {method} | {delta:g} | {len(ns)} | {pt:.3f}{ci_s} | {pt2:.3f}{ci2_s} | {pr:.3f} | {pa_s} | {aw_s} |")
        summary_rows.append({"method": method, "delta": delta, "n_keys": len(ns), "auroc": pt,
                             "ci_lo": ci[0] if ci else "", "ci_hi": ci[1] if ci else "",
                             "auroc_edits": pt2, "ci_lo_edits": ci2[0] if ci2 else "", "ci_hi_edits": ci2[1] if ci2 else "",
                             "parse_rate": round(pr, 4),
                             "pass@1_after": statistics.mean(pa) if all(v is not None for v in pa) else "",
                             "auroc_working": statistics.mean(aw) if all(v is not None for v in aw) else ""})
    (d / "paraphrase_results.json").write_text(json.dumps(per_run, indent=1))
    (d / "paraphrase_summary.md").write_text("\n".join(lines) + "\n")
    with open(d / "paraphrase_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)
    print("\n" + "\n".join(lines))
    print(f"\nwrote {d / 'paraphrase_summary.md'}; paired tests: python scripts/compare.py --sweep {d} --suffix _paraphrase")


def edited(code: str) -> str:
    """Paraphrase followed by the cheap edits; unchanged if the edits cannot be applied."""
    from canonmark.attacks import all_three
    out = all_three(code) if code.strip() else None
    return out if out is not None else code


def restore_top_level_names(orig: str, para: str) -> tuple[str, int]:
    """Give the paraphrase's top-level functions/classes back their original names, matched by position.
    Applied only when both define the same number of top-level definitions. Returns (code, names restored)."""
    import ast
    import io
    import tokenize

    def defs(code):
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            return None
        return [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]

    do, dp = defs(orig), defs(para)
    if not do or dp is None or len(do) != len(dp):
        return para, 0
    mapping = {p: o for o, p in zip(do, dp) if o != p}
    if not mapping:
        return para, 0
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(para).readline))
    except (tokenize.TokenError, SyntaxError):
        return para, 0
    new, prev = [], None
    for t in toks:
        if t.type == tokenize.NAME and t.string in mapping and prev != ".":
            t = t._replace(string=mapping[t.string])
        new.append(t)
        if t.type not in (tokenize.NL, tokenize.COMMENT, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            prev = t.string
    out = tokenize.untokenize(new)
    try:
        ast.parse(out)
    except SyntaxError:
        return para, 0
    return out, len(mapping)


def _top_level_defs(code: str) -> set[str]:
    import ast
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return set()
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def failure_report(orig_codes, para_codes, para_ok, tasks, orig_results, para_results, probs, path, n_examples=6):
    """Why does paraphrased code fail its tests? Only counts problems whose original passed."""
    from collections import Counter
    cats, examples = Counter(), []
    broken = 0
    for orig, para, valid, t, (o_ok, _), (p_ok, err) in zip(orig_codes, para_codes, para_ok, tasks,
                                                           orig_results, para_results):
        if not o_ok or p_ok:
            continue
        broken += 1
        ep = probs[t].get("entry_point")
        d_orig, d_para = _top_level_defs(orig), _top_level_defs(para)
        if not valid:
            cat = "paraphrase invalid (original code was scored)"
        elif ep and ep not in d_para:
            cat = f"entry function renamed or removed"
        elif d_orig - d_para:
            cat = "another top-level function/class renamed or removed"
        elif err in ("timeout", "syntax_error"):
            cat = err
        else:
            cat = (err.split(":")[0] or "error").strip()[:60]
        cats[cat] += 1
        if len(examples) < n_examples:
            examples.append((t, cat, err, orig, para))
    lines = [f"# Why paraphrased code fails ({broken} problems that passed before paraphrasing and fail after)", "",
             "| reason | problems |", "|---|---|"] + [f"| {c} | {n} |" for c, n in cats.most_common()]
    for t, cat, err, orig, para in examples:
        lines += ["", f"## {t}: {cat}", f"test error: `{err}`", "", "original:", "```python", orig.rstrip(), "```",
                  "", "paraphrased:", "```python", para.rstrip(), "```"]
    path.write_text("\n".join(lines) + "\n")
    print(f"\nparaphrase broke {broken} previously passing negatives; reasons:")
    for c, n in cats.most_common(8):
        print(f"  {n:4d}  {c}")
    print(f"examples: {path}\n")


def para_prompt_version():
    from canonmark.paraphrase import PROMPT_VERSION
    return PROMPT_VERSION


if __name__ == "__main__":
    main()

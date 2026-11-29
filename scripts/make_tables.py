"""Turn sweep / comparison / paraphrase outputs into LaTeX tables (booktabs) for the paper.

Writes into --out (default paper/tables/):
  results.tex     Pass@1 and AUROC per method and delta, clean and after each edit
                  (from sweep_summary.csv of --sweep, plus --with sweeps' CanonMark rows)
  compare.tex     paired comparisons (from a compare*.json written by scripts/compare.py)
  paraphrase.tex  detection after LLM paraphrasing (from paraphrase_summary.csv)
Only numbers are generated; captions are placeholders for you to write.

Example:
  python scripts/make_tables.py --sweep outputs/sweep_v2 --label CanonMark \
      --with "outputs/sweep_v2_body=CanonMark + body rule" \
      --compare outputs/sweep_v2_body/compare.json --paraphrase outputs/sweep_v2_body
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CONDS = [("clean", "Clean"), ("black", "black"), ("strip_comments", "No comm."), ("rename", "Rename"),
         ("all_three", "All three")]
NAMES = {"canonmark": "CanonMark", "kgw": "KGW", "hybrid": "Hybrid"}


def f(x, nd=3):
    return "--" if x in (None, "", "None") else f"{float(x):.{nd}f}"


def pm(m, sd, nd=3):
    if m in (None, "", "None"):
        return "--"
    s = f(m, nd)
    return s + (f"{{\\scriptsize$\\pm${f(sd, nd)}}}" if sd not in (None, "", "None", "0", "0.0") else "")


def results_table(rows_by_label, base_pass):
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{llcc" + "c" * len(CONDS) + "}", r"\toprule",
             r"Method & $\delta$ & Pass@1 & $\Delta$Pass@1 & \multicolumn{" + str(len(CONDS)) +
             r"}{c}{AUROC (vs.\ unwatermarked output)} \\",
             r"\cmidrule(lr){5-" + str(4 + len(CONDS)) + "}",
             " & & & & " + " & ".join(n for _, n in CONDS) + r" \\", r"\midrule",
             f"No watermark & -- & {f(base_pass)} & -- & " + " & ".join("--" for _ in CONDS) + r" \\", r"\midrule"]
    for label, rows in rows_by_label:
        for r in rows:
            cells = []
            for c, _ in CONDS:
                m = r.get(f"auroc_{c}_mean")
                lo, hi = r.get(f"auroc_{c}_ci_lo"), r.get(f"auroc_{c}_ci_hi")
                cell = f(m)
                if lo not in (None, "", "None"):
                    cell += f"{{\\scriptsize\\,[{f(lo, 2)},{f(hi, 2)}]}}"
                cells.append(cell)
            lines.append(f"{label(r)} & {float(r['delta']):g} & {pm(r['pass@1_mean'], r['pass@1_sd'])} & "
                         f"{f(r.get('delta_pass@1_mean'))} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\caption{TODO: write your own caption. Mean over keys ($\pm$ sd); "
              r"brackets: 95\% problem-level bootstrap CI of the key-averaged AUROC.}", r"\label{tab:results}",
              r"\end{table*}"]
    return "\n".join(lines) + "\n"


def compare_table(entries):
    conds = []
    for e in entries:
        for c in e["auroc"]:
            if c not in conds:
                conds.append(c)
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{ll" + "c" * (len(conds) + 1) + "}",
             r"\toprule", "A & B & " + " & ".join(dict(CONDS).get(c, c) for c in conds) + r" & $\Delta$Pass@1 \\",
             r"\midrule"]
    for e in entries:
        cells = []
        for c in conds:
            r = e["auroc"].get(c)
            if r is None:
                cells.append("--")
                continue
            sig = r.get("p_holm", r["p"]) < 0.05
            v = f"{r['d_auroc']:+.3f}{{\\scriptsize\\,[{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}]}}"
            cells.append(r"\textbf{" + v + "}" if sig else v)
        pr = e.get("pass")
        if pr:
            v = f"{pr['d_pass']:+.3f}{{\\scriptsize\\,[{pr['ci95'][0]:+.2f},{pr['ci95'][1]:+.2f}]}}"
            cells.append(r"\textbf{" + v + "}" if pr.get("p_holm", pr["p"]) < 0.05 else v)
        else:
            cells.append("--")
        def pretty(x):
            for k, v in NAMES.items():
                x = x.replace(k + " ", v + " ")
            return x.replace("δ", r"$\delta$").replace("@", r"@\,").replace("_", r"\_")
        a, b = pretty(e["a"]), pretty(e["b"])
        lines.append(f"{a} & {b} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{TODO: write your own caption. Paired bootstrap differences (A$-$B) with 95\% CIs; "
              r"bold: significant after Holm correction ($p<0.05$).}", r"\label{tab:compare}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def paraphrase_table(rows):
    edits = any(r.get("auroc_edits") not in (None, "") for r in rows)
    cols = "lc" + ("c" if edits else "") + "cc"
    head = "Method & Paraphrase" + (" & + all three edits" if edits else "") + r" & Pass@1 after & AUROC (working) \\"
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{" + cols + "}", r"\toprule", head,
             r"\midrule"]
    for r in rows:
        name = f"{NAMES.get(r['method'], r['method'])} $\\delta$={float(r['delta']):g}"
        ci = f"{{\\scriptsize\\,[{f(r['ci_lo'], 2)},{f(r['ci_hi'], 2)}]}}" if r.get("ci_lo") not in ("", None) else ""
        cells = [f"{f(r['auroc'])}{ci}"]
        if edits:
            ci2 = (f"{{\\scriptsize\\,[{f(r['ci_lo_edits'], 2)},{f(r['ci_hi_edits'], 2)}]}}"
                   if r.get("ci_lo_edits") not in ("", None) else "")
            cells.append(f"{f(r.get('auroc_edits'))}{ci2}")
        cells += [f(r["pass@1_after"]), f(r["auroc_working"])]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\caption{TODO: write your own caption.}",
              r"\label{tab:paraphrase}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--label", default="CanonMark", help="name of the main sweep's CanonMark rows")
    ap.add_argument("--with", dest="extra", action="append", default=[], metavar="DIR=LABEL")
    ap.add_argument("--compare", nargs="*", default=[], help="compare*.json files")
    ap.add_argument("--paraphrase", help="sweep dir containing paraphrase_summary.csv")
    ap.add_argument("--out", default="paper/tables")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = Path(a.sweep)
    rows = list(csv.DictReader(open(d / "sweep_summary.csv")))
    base = json.loads((d / "sweep_results.json").read_text()).get("unwatermarked", {}).get("pass@1")
    groups = [(lambda r: NAMES.get(r["method"], r["method"]) if r["method"] != "canonmark" else a.label,
               [r for r in rows if r["method"] != "kgw"])]
    for spec in a.extra:
        path, _, lab = spec.partition("=")
        xr = [r for r in csv.DictReader(open(Path(path) / "sweep_summary.csv")) if r["method"] != "kgw"]
        groups.append((lambda r, lab=lab: lab or r["method"], xr))
    groups.append((lambda r: "KGW", [r for r in rows if r["method"] == "kgw"]))
    (out / "results.tex").write_text(results_table([g for g in groups if g[1]], base))
    written = ["results.tex"]
    if a.compare:
        entries = [e for p in a.compare for e in json.loads(Path(p).read_text())]
        (out / "compare.tex").write_text(compare_table(entries))
        written.append("compare.tex")
    if a.paraphrase:
        prow = list(csv.DictReader(open(Path(a.paraphrase) / "paraphrase_summary.csv")))
        (out / "paraphrase.tex").write_text(paraphrase_table(prow))
        written.append("paraphrase.tex")
    print(f"wrote {', '.join(str(out / w) for w in written)}")


if __name__ == "__main__":
    main()

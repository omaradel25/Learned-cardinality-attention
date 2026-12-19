"""Summarize the targeted follow-up runs (docs/KNOWN_PROBLEMS.md, problems 1 to 3) into results/TARGETED.md.

    uv run python -m lca.targeted
"""
import numpy as np

from lca.config import RESULTS
from lca.summarize import TRAIN_MAX, fmt, load_results


def p95(rs, workload, select):
    """p95 q-error of the selected queries, one value per seed."""
    vals = []
    for r in rs:
        w = r["workloads"][workload]
        q = np.array(w["qerror"])
        keep = select(np.array(w["num_joins"]), np.array(w["true"]))
        if keep.any():
            vals.append(np.percentile(q[keep], 95))
    return vals


ALL = lambda nj, t: np.ones(len(nj), bool)
JOINS34 = lambda nj, t: nj >= 3
INSIDE = lambda nj, t: t <= TRAIN_MAX
ABOVE = lambda nj, t: t > TRAIN_MAX


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|---" * len(headers) + "|", *("| " + " | ".join(r) + " |" for r in rows)]


def section(title, note, headers, rows):
    return ["", f"## {title}", "", note, ""] + table(headers, rows) if rows else []


def main():
    runs = load_results()
    have = lambda n: n in runs
    md = ["# Targeted follow-up results", "", "Mean ± std over seeds. p95 q-error, lower is better."]

    names = [n for n in ("attn-stable", "attn-stable-colab", "attn-encdrop", "mscn-stable", "mscn-matched") if have(n)]
    rows = [[n, str(len(runs[n])), fmt(p95(runs[n], "synthetic", ALL)), fmt(p95(runs[n], "scale", ALL)),
             fmt(p95(runs[n], "scale", JOINS34)), fmt(p95(runs[n], "job-light", ALL))] for n in names]
    md += section("Problem 2: dropout placement (accuracy)",
                  "attn-encdrop puts dropout 0.1 in the per-element encoders like MSCN. attn-stable-colab is attn-stable retrained on the same GPU as the new runs. Compare attn-encdrop with that row, since the GPU alone moves results. If it matches within the seed spread, the original comparison stands.",
                  ["experiment", "seeds", "synthetic", "scale", "scale 3-4 joins", "job-light"], rows)

    names = [n for n in ("mscn-mc", "attn-mc", "attn-encdrop-mc") if have(n)]
    rows = [[n, w, fmt([r["workloads"][w]["uncertainty"]["spearman_std_vs_log_qerror"] for r in runs[n]])]
            for n in names for w in ("synthetic", "scale", "job-light")]
    md += section("Problem 2: dropout placement (uncertainty)",
                  "Spearman correlation between spread and error, higher is better.",
                  ["experiment", "workload", "Spearman"], rows)

    names = [n for n in ("mscn-stable", "mscn-unbounded", "mscn-unbounded-colab", "mscn-joinfeat", "attn-stable", "attn-stable-colab", "attn-unbounded", "attn-unbounded-colab", "attn-joinfeat") if have(n)]
    rows = [[n, fmt(p95(runs[n], "scale", INSIDE)), fmt(p95(runs[n], "scale", ABOVE)),
             fmt(p95(runs[n], "scale", lambda nj, t: nj == 3)), fmt(p95(runs[n], "scale", lambda nj, t: nj == 4)),
             fmt(p95(runs[n], "job-light", INSIDE)), fmt(p95(runs[n], "job-light", ALL))] for n in names]
    md += section("Problem 1: answer ceiling",
                  "joinfeat adds the table count as a head input and removes the sigmoid. Compare it with the -colab unbounded run of the same model (same GPU). If joinfeat helps, the 'above' and 4-join columns should drop while 'in range' stays about the same.",
                  ["experiment", "scale in range", "scale above", "scale 3 joins", "scale 4 joins", "job-light in range", "job-light all"], rows)

    rows = []
    for base in ("mscn-matched", "attn-stable"):
        rs = runs.get(base, []) + runs.get(base + "-s45", [])
        if rs:
            rows.append([base, str(len(rs)), fmt([r["workloads"]["job-light"]["overall"]["median"] for r in rs]),
                         fmt(p95(rs, "job-light", ALL)), fmt(p95(rs, "job-light", INSIDE))])
    md += section("Problem 3: more seeds on JOB-light",
                  "Seeds 1 to 3 from the original runs plus seeds 4 and 5 (the -s45 folders).",
                  ["experiment", "seeds", "median", "p95", "p95 in range"], rows)

    text = "\n".join(md) + "\n"
    (RESULTS / "TARGETED.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

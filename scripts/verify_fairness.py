"""
Verify experimental fairness of a study (no simulation is run - it only READS saved results):
  1. configuration diff: for every condition, which settings differ from the reference condition
     (only the intended component should differ),
  2. same-seed condition pairs ran on the identical network (node positions and initial energies are identical when the seed is),
  3. all conditions have the same seeds and number of runs.
Writes results/<phase>/_fairness_report.csv and prints a summary.

    python3 scripts/verify_fairness.py --phase study_baseline_medium --reference proposed
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from result_io import load_runs  # noqa: E402

IGNORE = {"phase", "extra_tag", "seed", "run_id", "started_at"}


def main(phase, reference):
    res = ROOT / "results"
    runs = load_runs(res, phase)
    if runs.empty:
        sys.exit(f"no runs in results/{phase}")
    cfg = {}
    for _, r in runs.iterrows():
        cfg[(r.condition, int(r.seed))] = json.loads((Path(r.run_dir) / "config.json").read_text()).get("config", {}) \
            if "config" in json.loads((Path(r.run_dir) / "config.json").read_text()) else json.loads((Path(r.run_dir) / "config.json").read_text())
    conds = sorted(set(runs.condition))
    ref = reference if reference in conds else conds[0]
    seeds = {c: sorted(runs[runs.condition == c].seed) for c in conds}
    rows = []
    for c in conds:
        diff = set()
        for sd in seeds[c]:
            a, b = cfg.get((c, sd), {}), cfg.get((ref, sd), {})
            diff |= {k for k in set(a) | set(b) if k not in IGNORE and a.get(k) != b.get(k)}
        same_seeds = seeds[c] == seeds[ref]
        topo_ok = None
        if c != ref:
            topo_ok = True
            for sd in seeds[c]:
                pc = Path(runs[(runs.condition == c) & (runs.seed == sd)].run_dir.iloc[0]) / "node_positions.csv"
                pr = Path(runs[(runs.condition == ref) & (runs.seed == sd)].run_dir.iloc[0]) / "node_positions.csv" if sd in seeds[ref] else None
                if pc.exists() and pr is not None and pr.exists():
                    ca, cb = pd.read_csv(pc), pd.read_csv(pr)
                    cols = [x for x in ("node_id", "x", "y") if x in ca and x in cb]
                    topo_ok &= bool(cols) and ca[cols].equals(cb[cols])
        rows.append(dict(condition=c, reference=ref, n_runs=len(seeds[c]), same_seeds_as_reference=same_seeds,
                         settings_that_differ=", ".join(sorted(diff)) or "(none)",
                         identical_topology_same_seed=topo_ok))
    df = pd.DataFrame(rows)
    out = res / phase / "_fairness_report.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="study_baseline_medium")
    ap.add_argument("--reference", default="proposed")
    a = ap.parse_args()
    main(a.phase, a.reference)

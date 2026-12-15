"""
Small shared helpers to READ saved results (nothing here runs a simulation).

  load_runs(results_dir, phase)   one row per COMPLETED run: condition, seed, run_dir + every key of its summary.json
  holm(p)                         Holm-Bonferroni adjusted p-values
  ci_paired(d)                    95 % t-interval of a paired difference
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def _read_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def load_runs(results_dir, phase_root):
    """one row per COMPLETED run: condition, seed, run_dir + every summary key"""
    rows = []
    base = Path(results_dir) / phase_root
    if not base.exists():
        return pd.DataFrame()

    def _add(run_dir, cond):
        summ = _read_json(run_dir / "summary.json")
        cfg = _read_json(run_dir / "config.json") or {}
        if summ is None:
            return
        row = dict(condition=cond, seed=int(cfg.get("seed", summ.get("seed", -1))), run_dir=str(run_dir))
        row.update({k: v for k, v in summ.items() if k != "seed"})
        rows.append(row)

    for child in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if (child / "summary.json").exists():          # flat layout
            _add(child, phase_root)
        else:                                           # <condition>/<run_id>/ layout
            for run_dir in sorted(p for p in child.iterdir() if p.is_dir()):
                _add(run_dir, child.name)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def ci_paired(d, level=0.95):
    d = np.asarray(d, float)
    h = stats.sem(d) * stats.t.ppf((1 + level) / 2, len(d) - 1)
    return d.mean() - h, d.mean() + h

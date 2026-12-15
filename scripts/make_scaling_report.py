"""
Cross-network-size summary (tables + figures + figure data) of the size study.  No simulation here: it reads the finished runs.

  N = 60 (the main network)   results/study_baseline_medium/      <- the main medium-load experiment, not simulated a second time
  N = 30, 120, 240            results/study_scaling_N30|N120|N240/

What is held constant at every N (so the sweep changes ONE thing, the size of the network) - see run_studies.scale_cfg:
  node density (area ~ N), per-node packet rate and traffic load (medium), simulated time per episode (steps_per_episode ~ N),
  episodes, seeds, cluster-head ratio (1 head per 10 nodes), one central gateway, radio / energy model, reward, features,
  and the condition settings of every method (identical to baseline_medium).

Network-wide totals grow with N for ANY method, so the scaling figure uses PER-NODE values (and PDR / delay, which are intensive).
Every comparison between methods is made at the SAME N (paired over seeds, Holm-corrected within each N and metric).

    python3 scripts/make_scaling_report.py
Outputs: results/study_scaling/_report/  and  figures/study_scaling/ (+ data/ with the numbers behind every figure).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "pytorch"))
from result_io import load_runs, holm, ci_paired  # noqa: E402
import run_studies as rs  # noqa: E402
import make_guideline_results as mg  # noqa: E402

PHASE = "study_scaling"
FAMILIES = list(rs.SCALING_FAMILIES) + list(rs.SCALING_NON_LEARNING)
# key, label, scale, decimals, higher_is_better
MET = [
    ("pdr", "PDR (last 10 episodes)", 1, 3, True),
    ("delay_ms", "E2E delay (ms)", 1, 1, False),
    ("energy_per_node_j", "Total energy per node, ALL costs (J/node)", 1, 3, False),
    ("ctrl_per_node_kb", "Control bytes per node (kB/node)", 1, 3, False),
    ("energy_per_delivered_mj", "Energy per delivered packet, ALL costs (mJ)", 1, 2, False),
    ("fl_per_node_kb", "FL bytes per node (kB/node)", 1, 3, False),
    ("total_energy_j", "Total energy, whole network (J)", 1, 2, False),
    ("total_ctrl_kb", "Control bytes, whole network (kB)", 1, 1, False),
    ("connected_pct", "Nodes that can reach the gateway (%)", 1, 1, True),
]
TEST_KEYS = ["pdr", "delay_ms", "energy_per_node_j", "ctrl_per_node_kb"]
COLORS = {"proposed": "#C44E52", "flat_dqn": "#8172B3", "hierfavg": "#4C72B0", "manogaran_ddqn_fl": "#55A868", "suresh_fdrl": "#DD8452",
          "fedada": "#64B5CD", "etx_shortest": "#333333", "energy_aware": "#777777", "aodv_like": "#AAAAAA"}


def _runs_at(res, n):
    phase = rs.scaling_phase(n)
    r = load_runs(res, phase)
    if r.empty:
        return None
    r = mg._prepare(r)
    r = r[r.condition.isin(FAMILIES)].copy()
    if r.empty:
        return None
    r["N"] = n
    r["family"] = r.condition
    r["pdr"] = r["pkt_pdr_last10"].astype(float)
    r["delay_ms"] = r["pkt_e2e_delay_ms_last10"].astype(float)
    r["energy_per_node_j"] = r["total_energy_all_j"].astype(float) / n
    r["ctrl_per_node_kb"] = r["total_ctrl_all_bytes"].astype(float) / n / 1e3
    r["energy_per_delivered_mj"] = r["energy_all_per_delivered_mj"].astype(float)
    r["fl_per_node_kb"] = r["fl_total_bytes"].astype(float) / n / 1e3
    r["total_energy_j"] = r["total_energy_all_j"].astype(float)
    r["total_ctrl_kb"] = r["total_ctrl_all_bytes"].astype(float) / 1e3
    r["connected_pct"] = 100.0 * r["pkt_active_sources"].astype(float) / n if "pkt_active_sources" in r else np.nan
    return r


def _settings(res, n):
    """what was actually simulated at size n, read back from the saved config.json files (not from the registry).
    The learned runs store area and CH cap; the non-learning baselines are cross-checked on node count and events per episode."""
    base = Path(res) / rs.scaling_phase(n)

    def cfgs(cond):
        out_ = []
        for f in sorted(base.glob(f"{cond}/*/config.json")):
            try:
                out_.append(json.load(open(f)))
            except Exception:
                pass
        return out_

    prop = cfgs("proposed")
    if not prop:
        return None
    c = prop[0]
    area = c.get("area_size") or rs.AREA_M
    row = dict(N=n, source=rs.scaling_phase(n), proposed_runs=len(prop), seeds=sorted({int(x.get("seed", -1)) for x in prop}),
               n_nodes=c.get("n_nodes"), area_m=round(float(area), 1), density_nodes_per_km2=round(n / float(area) ** 2 * 1e6, 1),
               max_chs=c.get("max_chs"), steps_per_episode=c.get("steps_per_episode"), episodes=c.get("episodes"), traffic_load=c.get("traffic_load"))
    for cond in rs.SCALING_NON_LEARNING[:1]:
        b = cfgs(cond)
        if b:
            row.update(etx_n_nodes=b[0].get("n_nodes"), etx_steps_per_episode=b[0].get("steps_per_episode"))
    return row


def _ci(x):
    return mg._ci(x)


def main(results_dir=None, fig_root=None):
    res = Path(results_dir) if results_dir else ROOT / "results"
    fig = Path(fig_root or ROOT / "figures") / PHASE
    out = res / PHASE / "_report"
    (fig / "data").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    per = {n: _runs_at(res, n) for n in rs.SCALE_NODES}
    have = [n for n in rs.SCALE_NODES if per[n] is not None]
    missing = [n for n in rs.SCALE_NODES if per[n] is None]
    if len(have) < 2:
        print(f"[scaling] need at least 2 network sizes with finished runs (found {have}); run: python3 scripts/run_studies.py --study scaling")
        return None
    if missing:
        print(f"[scaling] sizes without finished runs (left out): {missing}")
    allr = pd.concat([per[n] for n in have], ignore_index=True)
    fams = [f for f in FAMILIES if f in set(allr.family)]
    lab = lambda f: mg.PRETTY.get(f, f)

    # ---------------------------------------------------------------- what was simulated at each N (provenance)
    st = [x for x in (_settings(res, n) for n in have) if x]
    pd.DataFrame(st).to_csv(out / "settings_by_N.csv", index=False)

    # ---------------------------------------------------------------- mean / std / 95 % CI per (N, method, metric)
    rows = []
    for n in have:
        for f in fams:
            g = per[n][per[n].family == f]
            if g.empty:
                continue
            for k, l, sc, dec, _ in MET:
                x = g[k].astype(float).values * sc
                lo, hi = _ci(x)
                sd = float(np.nanstd(x, ddof=1)) if len(x) > 1 else np.nan
                rows.append(dict(N=n, family=f, label=lab(f), metric=k, metric_label=l, mean=float(np.nanmean(x)), std=sd, ci95_lo=lo,
                                 ci95_hi=hi, n_seeds=len(x), per_seed=";".join(f"{v:.6g}" for v in x)))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "table_by_N.csv", index=False)
    md = []
    for k, l, sc, dec, _ in MET:
        d = tab[tab.metric == k]
        if d.empty:
            continue
        md += [f"### {l}", "", "| method | " + " | ".join(f"N={n}" for n in have) + " |", "|---|" + "---|" * len(have)]
        for f in fams:
            cells = []
            for n in have:
                r = d[(d.N == n) & (d.family == f)]
                cells.append("-" if r.empty else f"{mg._fmt(r['mean'].iloc[0], dec)} ± {mg._fmt(r['std'].iloc[0], dec)}")
            md.append(f"| {lab(f)} | " + " | ".join(cells) + " |")
        md.append("")
    (out / "table_by_N.md").write_text("\n".join(md))

    # ---------------------------------------------------------------- paired tests: method vs proposed, at the SAME N
    trows = []
    for n in have:
        ref = per[n][per[n].family == "proposed"].set_index("seed")
        for k, l, sc, dec, hib in MET:
            if k not in TEST_KEYS and k not in ("energy_per_delivered_mj", "fl_per_node_kb"):
                continue
            part = []
            for f in fams:
                if f == "proposed":
                    continue
                o = per[n][per[n].family == f].set_index("seed")
                sd = sorted(set(ref.index) & set(o.index))
                if len(sd) < 3:
                    continue
                a, b = o.loc[sd, k].astype(float).values, ref.loc[sd, k].astype(float).values
                if np.isnan(a).any() or np.isnan(b).any():
                    continue
                d = a - b
                p = float(stats.ttest_rel(a, b).pvalue) if np.ptp(d) > 0 else np.nan
                lo, hi = ci_paired(d)
                part.append(dict(N=n, metric=k, metric_label=l, comparison=f"{f} minus proposed", n_pairs=len(sd), mean_diff=d.mean(), ci95_lo=lo,
                                 ci95_hi=hi, rel_diff_pct_of_proposed=100.0 * d.mean() / b.mean() if b.mean() else np.nan,
                                 rel_ci95_lo_pct=100.0 * lo / b.mean() if b.mean() else np.nan, rel_ci95_hi_pct=100.0 * hi / b.mean() if b.mean() else np.nan,
                                 p_raw=p, proposed_better=bool((d.mean() > 0) == hib) if d.mean() != 0 else False))
            adj = holm([r["p_raw"] if not np.isnan(r["p_raw"]) else 1.0 for r in part]) if part else []
            for r, a_ in zip(part, adj):
                r["p_holm"] = float(a_)
                r["significant_holm_0.05"] = bool(a_ < 0.05)
            trows += part
    tdf = pd.DataFrame(trows)
    tdf.to_csv(out / "tests_vs_proposed_by_N.csv", index=False)

    # ---------------------------------------------------------------- figures
    xs = np.array(have, float)

    def lines(ax, k, ylabel, title=None):
        d = tab[tab.metric == k]
        data = []
        for f in fams:
            g = d[d.family == f].sort_values("N")
            if g.empty:
                continue
            learned = f in rs.SCALING_FAMILIES
            ax.plot(g.N, g["mean"], "o-" if learned else "s--", color=COLORS.get(f, "k"), lw=2.6 if f == "proposed" else 1.4,
                    ms=6 if f == "proposed" else 4, label=lab(f), zorder=5 if f == "proposed" else 2)
            if f == "proposed":
                ax.fill_between(g.N, g.ci95_lo, g.ci95_hi, color=COLORS[f], alpha=0.15)     # bands of all methods would overlap; paired CIs are in row 2
            data.append(g)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(v)) for v in xs])
        ax.minorticks_off()
        ax.set_xlabel("number of nodes N  (60 = main experiment)")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title or ylabel, fontsize=9)
        ax.grid(alpha=0.3)
        return pd.concat(data) if data else pd.DataFrame()

    def rel_panel(ax, k, title):
        """difference of every method to the proposed method AT THE SAME N, in % of the proposed value, with the paired 95 % CI"""
        d = tdf[tdf.metric == k] if len(tdf) else tdf
        others = [f for f in fams if f != "proposed"]
        shifts = np.linspace(-0.12, 0.12, max(1, len(others)))
        shown = []
        for f, sh in zip(others, shifts):
            g = d[d.comparison == f"{f} minus proposed"].sort_values("N") if len(d) else d
            if g.empty:
                continue
            y = g.rel_diff_pct_of_proposed.values
            ax.errorbar(g.N.values * 2.0 ** sh, y, yerr=[y - g.rel_ci95_lo_pct.values, g.rel_ci95_hi_pct.values - y],
                        fmt="o" if f in rs.SCALING_FAMILIES else "s", ms=4, color=COLORS.get(f, "k"), capsize=2, lw=1, label=lab(f))
            shown.append(g)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(v)) for v in xs])
        ax.minorticks_off()
        ax.set_xlabel("number of nodes N")
        ax.set_ylabel("% of the proposed method's value", fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
        return pd.concat(shown) if shown else pd.DataFrame()

    def save(f, name, frame, shown, rel=None):
        h, lb = shown.get_legend_handles_labels()
        f.legend(h, lb, loc="lower center", ncol=min(5, len(lb)), fontsize=8, frameon=False)
        f.suptitle("Network-size study: density, per-node load, simulated time and CH ratio are constant; N = 60 is the main experiment", fontsize=10)
        f.tight_layout(rect=(0, 0.07, 1, 0.96))
        f.savefig(fig / f"{name}.png", dpi=150)
        plt.close(f)
        frame.to_csv(fig / "data" / f"{name}.csv", index=False)
        if rel is not None and len(rel):
            rel.to_csv(fig / "data" / f"{name}_relative.csv", index=False)

    idx = []
    f1, axs = plt.subplots(2, 4, figsize=(20, 9.2))
    tkeys = [m for m in MET if m[0] in TEST_KEYS]
    parts = [lines(ax, k, l) for ax, (k, l, *_r) in zip(axs[0], tkeys)]
    rels = [rel_panel(ax, k, "difference to proposed, same N (paired 95 % CI)\n" + ("positive = baseline higher" if k != "pdr" else "positive = baseline delivers more"))
            for ax, (k, *_r) in zip(axs[1], tkeys)]
    save(f1, "fig_scaling", pd.concat(parts), axs[0, 0], rel=pd.concat([r for r in rels if len(r)]) if any(len(r) for r in rels) else None)
    idx.append(("fig_scaling.png", "fig_scaling.csv, fig_scaling_relative.csv", "row 1: PDR, delay, ENERGY PER NODE, CONTROL BYTES PER NODE vs N (intensive metrics, comparable across N); "
                "row 2: every method's difference to the proposed method at the SAME N in % with the paired 95 % CI"))
    f2, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    parts = [lines(axs[0], "energy_per_delivered_mj", "Energy per delivered packet (mJ)"), lines(axs[1], "fl_per_node_kb", "FL bytes per node (kB/node)"),
             lines(axs[2], "connected_pct", "Nodes that can reach the gateway (%)")]
    save(f2, "fig_scaling_efficiency", pd.concat(parts), axs[0])
    idx.append(("fig_scaling_efficiency.png", "fig_scaling_efficiency.csv", "energy per delivered packet, FL bytes per node, connectivity"))
    f3, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    parts = [lines(axs[0], "total_energy_j", "Total energy, whole network (J)"), lines(axs[1], "total_ctrl_kb", "Control bytes, whole network (kB)")]
    save(f3, "fig_scaling_totals", pd.concat(parts), axs[0])
    idx.append(("fig_scaling_totals.png", "fig_scaling_totals.csv", "network-wide TOTALS (they grow with N for every method; use fig_scaling for comparisons)"))

    lines_ = ["# Figures of study_scaling", "", "| figure | numbers behind it | shows |", "|---|---|---|"] + [f"| `{a}` | `{b}` | {c} |" for a, b, c in idx]
    lines_ += ["", "Tables: `results/study_scaling/_report/` (`table_by_N.csv|md`, `tests_vs_proposed_by_N.csv` - paired, same N, Holm-corrected within each N and metric,",
               "`settings_by_N.csv` - what was actually simulated at each N, read back from the saved configs).",
               "Per-N full reports (overview, Pareto, breakdowns): `results/study_baseline_medium/_report` (N = 60) and `results/study_scaling_N*/_report`."]
    (fig / "INDEX.md").write_text("\n".join(lines_))
    print(f"[scaling] sizes {have} -> {out}   figures -> {fig}")
    return tab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=None)
    ap.add_argument("--fig_root", default=None)
    a = ap.parse_args()
    main(a.results_dir, a.fig_root)

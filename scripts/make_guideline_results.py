"""
RA-HFRL v10 - results exporter for every study.  Reads results/study_<name>/<condition>/<run_id>/ and writes EVERYTHING that
can be reported, organised so that every figure has its numbers next to it:

results/study_<name>/_report/                      (tables)
    table_mean_ci.csv | .md | .tex                 mean, std and 95 % CI (t-interval over seeds) of every metric, one row per condition
    per_seed_metrics.csv                           long format: condition, seed, metric, value   (every number of every run)
    tests_vs_reference.csv                         paired t-test vs the reference (same seeds), Holm correction, mean difference + 95 % CI, Cohen dz
    pareto.csv                                     PDR-constrained Pareto analysis (feasible = PDR >= 95 % of the best mean PDR)
    energy_breakdown.csv / comm_breakdown.csv      where the joules / bytes go, per condition
    all_runs_summary.csv                           the summary.json of every run, one row per run

figures/study_<name>/                              (figures)  +  figures/study_<name>/data/  (the exact numbers behind each figure)
    fig_overview.png                               PDR, delay, total energy (ALL costs), control bytes - bars with 95 % CI
    fig_pdr.png, fig_delay.png, fig_energy_total.png, fig_comm_bytes.png      one figure per objective
    fig_energy_breakdown.png, fig_comm_breakdown.png                           stacked bars
    fig_pareto.png                                 control bytes vs total energy, colour = delay, ring = PDR-feasible and non-dominated
    fig_curves_pdr.png, fig_curves_delay.png       learning curves (mean +/- 95 % CI over seeds) from the episode logs
    fig_sweep.png                                  (sweep studies) metric vs the swept parameter
    INDEX.md                                       which file shows what, and which CSV holds its data

Objectives of the guideline: (1) less communication, (2) less energy - ALL costs incl. beacons, control, FL, DQN inference + training,
(3) lower end-to-end latency, (4) PDR kept high.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)      # all-NaN columns (e.g. no learning traffic for baselines)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from result_io import load_runs, holm, ci_paired  # noqa: E402

# key, label, scale, decimals, higher_is_better, objective
METRICS = [
    ("pkt_pdr_last10", "PDR", 1, 3, True, "PDR"),
    ("pkt_pdr", "PDR, whole run", 1, 3, True, "PDR"),
    ("pkt_e2e_delay_ms_last10", "E2E delay (ms)", 1, 1, False, "Latency"),
    ("pkt_e2e_p95_ms_last10", "E2E delay p95 (ms)", 1, 1, False, "Latency"),
    ("total_energy_all_j", "Total energy, ALL costs (J)", 1, 2, False, "Energy"),
    ("energy_all_per_delivered_mj", "Energy / delivered pkt, ALL costs (mJ)", 1, 2, False, "Energy"),
    ("pkt_energy_total_j", "Radio energy (J)", 1, 2, False, "Energy"),
    ("energy_data_j", "  data TX+RX (J)", 1, 3, False, "Energy"),
    ("energy_beacon_j", "  beacons TX+RX (J)", 1, 3, False, "Energy"),
    ("energy_routing_ctrl_j", "  routing control: SDN reports / push / discovery (J)", 1, 3, False, "Energy"),
    ("energy_sdn_health_j", "  SDN health + role control (J)", 1, 3, False, "Energy"),
    ("energy_member_to_ch_j", "  member -> CH experiences (J)", 1, 3, False, "Energy"),
    ("energy_fl_models_j", "  FL model upload + broadcast + weight delivery (J)", 1, 3, False, "Energy"),
    ("compute_energy_all_j", "MCU compute, modelled (J)", 1, 4, False, "Energy"),
    ("energy_inference_j", "  DQN inference (J)", 1, 4, False, "Energy"),
    ("energy_training_j", "  DQN training incl. TD prep (J)", 1, 4, False, "Energy"),
    ("energy_filter_j", "  CMI filter (J)", 1, 5, False, "Energy"),
    ("total_ctrl_all_bytes", "Control bytes: learning + beacon + SDN (kB)", 1e-3, 1, False, "Communication"),
    ("fl_total_bytes", "FL bytes: member->CH + CH->SDN + SDN->nodes (kB)", 1e-3, 1, False, "Communication"),
    ("bytes_member_to_ch", "  member -> CH records (kB)", 1e-3, 1, False, "Communication"),
    ("bytes_ch_to_sdn", "  CH -> SDN model uploads (kB)", 1e-3, 1, False, "Communication"),
    ("bytes_sdn_to_nodes", "  SDN -> CH -> nodes model downlink (kB)", 1e-3, 1, False, "Communication"),
    ("beacon_bytes", "Beacon bytes (kB)", 1e-3, 1, False, "Communication"),
    ("n_fl_rounds", "FL aggregation rounds", 1, 1, False, "Communication"),
    ("n_fwd_deliveries", "CH -> members weight deliveries", 1, 1, False, "Communication"),
    ("pct_stage1_retained", "Records retained by CMI filter (%)", 1, 1, False, "Communication"),
    ("pct_kept_by_critical", "Records kept only because critical (% of events)", 1, 2, False, "Communication"),
    ("n_critical_link_failure", "critical: link failure / packet drop", 1, 0, False, "Events"),
    ("n_critical_route_failure", "critical: route failure", 1, 0, False, "Events"),
    ("n_critical_congestion", "critical: congestion", 1, 0, False, "Events"),
    ("n_critical_neighbour_loss", "critical: neighbour loss", 1, 0, False, "Events"),
    ("total_train_steps", "Training steps", 1, 0, False, "Compute"),
    ("forward_latency_mean_ms", "Time before next-hop selection (ms)", 1, 3, False, "Latency"),
    ("pkt_hops_mean_last10", "Mean hops", 1, 2, False, "Latency"),
    ("pkt_loop_events", "Routing-loop events (must be 0)", 1, 0, False, "Reliability"),
    ("pkt_dead_nodes", "Dead nodes", 1, 1, False, "Reliability"),
    ("n_handover_events", "CH handovers", 1, 1, False, "Stability"),
]
KEY_OBJ = ["pkt_pdr_last10", "pkt_e2e_delay_ms_last10", "total_energy_all_j", "total_ctrl_all_bytes"]
FIG_NAME = {"pkt_pdr_last10": "fig_pdr", "pkt_e2e_delay_ms_last10": "fig_delay",
            "total_energy_all_j": "fig_energy_total", "total_ctrl_all_bytes": "fig_comm_bytes"}
ENERGY_PARTS = [("energy_data_j", "data TX+RX"), ("energy_beacon_j", "beacons"), ("energy_routing_ctrl_j", "routing control"),
                ("energy_sdn_health_j", "SDN health/role"), ("energy_member_to_ch_j", "member->CH records"),
                ("energy_fl_models_j", "FL models + delivery"), ("energy_inference_j", "DQN inference"),
                ("energy_training_j", "DQN training"), ("energy_filter_j", "CMI filter")]
COMM_PARTS = [("beacon_bytes", "beacons"), ("bytes_member_to_ch", "member->CH records"), ("bytes_ch_to_sdn", "CH->SDN uploads"),
              ("bytes_sdn_to_nodes", "SDN->CH->nodes weights"), ("other_ctrl_bytes", "SDN health/role + routing control")]

PRETTY = {
    "proposed": "RA-HFRL (proposed)", "flat_dqn": "Flat DQN (no SDN / CMI / FL)", "dqn_wo_fl": "DQN without FL (CH-local)",
    "fedavg_cloud": "FedAvg-cloud (McMahan)", "hierfavg": "HierFAVG (Liu et al., k1=10,k2=2)",
    "hierfavg_k5": "HierFAVG (k1=5,k2=2)", "hierfavg_k20": "HierFAVG (k1=20,k2=2)",
    "manogaran_ddqn_fl": "Manogaran 2025 (DDQN-FL)", "suresh_fdrl": "Suresh 2024 (FDRL)",
    "fedada": "FedAda 2024 (adaptive)",
    "aodv_like": "AODV-like (min-hop + discovery)", "etx_shortest": "ETX shortest path", "energy_aware": "Energy-aware ETX",
    "hopcount": "Min-hop static", "geographic": "Geographic greedy", "best_link": "Best-link greedy", "random": "Random next hop",
}
NON_LEARNING = ("aodv_like", "etx_shortest", "energy_aware", "hopcount", "geographic", "best_link", "random")


def _fmt(v, dec):
    return "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{dec}f}"


def _ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan,) * 2
    h = stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)
    return float(x.mean() - h), float(x.mean() + h)


def _prepare(runs):
    runs = runs.copy()
    for k in ("fl_total_bytes", "bytes_member_to_ch", "bytes_ch_to_sdn", "bytes_sdn_to_nodes", "beacon_bytes", "total_ctrl_all_bytes",
              "total_energy_all_j"):
        if k not in runs:
            runs[k] = 0.0
    runs["other_ctrl_bytes"] = (runs["total_ctrl_all_bytes"] - runs["beacon_bytes"] - runs["bytes_member_to_ch"]
                                - runs["bytes_ch_to_sdn"] - runs["bytes_sdn_to_nodes"]).clip(lower=0)
    deliv = runs["pkt_delivered"].clip(lower=1) if "pkt_delivered" in runs else 1.0
    runs["energy_all_per_delivered_mj"] = 1000.0 * runs["total_energy_all_j"] / deliv
    for k, _ in ENERGY_PARTS:
        if k not in runs:
            runs[k] = 0.0
    return runs


def _bars(ax, d, conds, name, color, ylabel):
    d = d.set_index("condition").reindex([c for c in conds if c in set(d.condition)])
    yerr = np.vstack([d["mean"] - d["ci95_lo"], d["ci95_hi"] - d["mean"]])
    ax.bar(range(len(d)), d["mean"], yerr=np.nan_to_num(yerr), capsize=2, color=[color(c) for c in d.index])
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels([name(c) for c in d.index], rotation=70, ha="right", fontsize=7)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def _episode_curves(runs, conds, col):
    """mean +/- 95 % CI over seeds of an episode_metrics column, per condition"""
    rows = []
    for c in conds:
        frames = []
        for _, r in runs[runs.condition == c].iterrows():
            f = Path(r["run_dir"]) / "episode_metrics.csv"
            if f.exists():
                df = pd.read_csv(f, usecols=lambda x: x in ("episode", col))
                if col in df:
                    frames.append(df.assign(seed=r["seed"]))
        if not frames:
            continue
        allf = pd.concat(frames)
        for ep, g in allf.groupby("episode"):
            lo, hi = _ci(g[col].values)
            rows.append(dict(condition=c, episode=int(ep), mean=float(g[col].mean()), ci95_lo=lo, ci95_hi=hi, n=len(g)))
    return pd.DataFrame(rows)


def export_study(phase, reference="proposed", order=None, sweep=None, fig_root=None, pdr_floor_rel=0.95, results_dir=None):
    res = Path(results_dir) if results_dir else ROOT / "results"
    out = res / phase / "_report"
    fig = Path(fig_root or ROOT / "figures") / phase
    (fig / "data").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(res, phase)
    if runs.empty:
        print(f"[{phase}] no finished runs - nothing to export")
        return None
    runs = _prepare(runs)
    conds = [c for c in (order or []) if c in set(runs.condition)] + \
            [c for c in sorted(set(runs.condition)) if c not in (order or [])]
    name = lambda c: PRETTY.get(c, c)
    mets = [m for m in METRICS if m[0] in runs.columns and runs[m[0]].notna().any()]
    index = []

    # ---------------------------------------------------------------- tables: mean +/- std [95 % CI] + every per-seed number
    rows, num, long_rows = [], [], []
    for c in conds:
        g = runs[runs.condition == c]
        r = {"condition": c, "label": name(c), "n_seeds": len(g)}
        for k, lab, sc, dec, _, _ in mets:
            x = g[k].astype(float).values * sc
            lo, hi = _ci(x)
            sd = float(np.nanstd(x, ddof=1)) if len(x) > 1 else np.nan
            r[lab] = f"{_fmt(np.nanmean(x), dec)} ± {_fmt(sd, dec)} [{_fmt(lo, dec)}, {_fmt(hi, dec)}]"
            num.append(dict(condition=c, label_condition=name(c), metric=k, label=lab, mean=float(np.nanmean(x)), std=sd,
                            ci95_lo=lo, ci95_hi=hi, n=len(x), per_seed=";".join(f"{v:.6g}" for v in x)))
            for sd_, v in zip(g["seed"].values, x):
                long_rows.append(dict(condition=c, seed=int(sd_), metric=k, label=lab, value=float(v)))
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "table_mean_ci.csv", index=False)
    t2 = tab.drop(columns=["condition"])
    md = ["| " + " | ".join(map(str, t2.columns)) + " |", "|" + "---|" * len(t2.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in t2.values]
    (out / "table_mean_ci.md").write_text("\n".join(md))
    short = tab[["label", "n_seeds"] + [m[1] for m in mets if m[0] in KEY_OBJ]]
    (out / "table_mean_ci.tex").write_text(short.to_latex(index=False, escape=True))
    numdf = pd.DataFrame(num)
    numdf.to_csv(fig / "data" / "metrics_mean_std_ci.csv", index=False)
    pd.DataFrame(long_rows).to_csv(out / "per_seed_metrics.csv", index=False)
    runs.drop(columns=["run_dir"]).to_csv(out / "all_runs_summary.csv", index=False)

    # ---------------------------------------------------------------- paired tests vs reference
    trows = []
    if reference in set(conds):
        ref = runs[runs.condition == reference].set_index("seed")
        for k, lab, sc, dec, hib, obj in mets:
            part = []
            for c in conds:
                if c == reference:
                    continue
                o = runs[runs.condition == c].set_index("seed")
                sd = sorted(set(ref.index) & set(o.index))
                if len(sd) < 3:
                    continue
                a, b = o.loc[sd, k].astype(float).values, ref.loc[sd, k].astype(float).values
                if np.isnan(a).any() or np.isnan(b).any():
                    continue
                d = a - b
                p = float(stats.ttest_rel(a, b).pvalue) if np.ptp(d) > 0 else np.nan
                lo, hi = ci_paired(d)
                dz = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan
                part.append(dict(metric=lab, objective=obj, comparison=f"{c} minus {reference}", n_pairs=len(sd),
                                 mean_diff=d.mean() * sc, ci95_lo=lo * sc, ci95_hi=hi * sc, cohen_dz=dz, p_raw=p,
                                 reference_better=bool((d.mean() > 0) == hib) if d.mean() != 0 else False))
            adj = holm([r["p_raw"] if not np.isnan(r["p_raw"]) else 1.0 for r in part]) if part else []
            for r, a_ in zip(part, adj):
                r["p_holm"] = float(a_)
                r["significant_holm_0.05"] = bool(a_ < 0.05)
            trows += part
    pd.DataFrame(trows).to_csv(out / "tests_vs_reference.csv", index=False)

    # ---------------------------------------------------------------- PDR-constrained Pareto set
    piv = numdf[numdf.metric.isin(KEY_OBJ)].pivot(index="condition", columns="metric", values="mean")
    pareto = None
    if "pkt_pdr_last10" in piv:
        floor = pdr_floor_rel * piv["pkt_pdr_last10"].max()
        feas = piv[piv["pkt_pdr_last10"] >= floor].copy()
        cols = [c for c in ["total_ctrl_all_bytes", "total_energy_all_j", "pkt_e2e_delay_ms_last10"] if c in feas]
        keep = []
        for c in feas.index:
            dom = any((feas.loc[o, cols] <= feas.loc[c, cols]).all() and (feas.loc[o, cols] < feas.loc[c, cols]).any()
                      for o in feas.index if o != c)
            keep.append(not dom)
        piv["feasible_pdr"] = piv.index.isin(feas.index)
        piv["pareto_optimal"] = False
        piv.loc[feas.index, "pareto_optimal"] = keep
        piv.insert(0, "pdr_floor", floor)
        piv.to_csv(out / "pareto.csv")
        piv.to_csv(fig / "data" / "fig_pareto.csv")
        pareto = piv

    # ---------------------------------------------------------------- breakdown tables
    def breakdown(parts, fname):
        rows_ = []
        for c in conds:
            g = runs[runs.condition == c]
            rows_.append(dict(condition=c, label=name(c), **{lab: float(g[k].astype(float).mean()) for k, lab in parts if k in g}))
        d_ = pd.DataFrame(rows_)
        d_.to_csv(out / fname, index=False)
        d_.to_csv(fig / "data" / fname, index=False)
        return d_
    ebd = breakdown(ENERGY_PARTS, "energy_breakdown.csv")
    cbd = breakdown(COMM_PARTS, "comm_breakdown.csv")

    # ---------------------------------------------------------------- figures
    def palette(c):
        if c == reference:
            return "#C44E52"                       # red: the reference (proposed)
        base = c.rsplit("_N", 1)[0] if "_N" in c else c
        return "#4C72B0" if base in NON_LEARNING or base.startswith(("fedavg", "hierfavg", "flat_dqn", "dqn_wo_fl", "manogaran", "suresh", "fedada")) else "#8c8c8c"
    title_suffix = "red = reference, blue = baselines, grey = variants of the proposed method"

    def savefig(f, fname, data=None, desc=""):
        f.tight_layout()
        f.savefig(fig / fname, dpi=160)
        plt.close(f)
        if data is not None:
            dn = fname.replace(".png", ".csv")
            data.to_csv(fig / "data" / dn, index=False)
            index.append((fname, f"data/{dn}", desc))
        else:
            index.append((fname, "data/metrics_mean_std_ci.csv", desc))

    f, axs = plt.subplots(1, 4, figsize=(22, 5.2))
    for ax, k in zip(axs, KEY_OBJ):
        if k not in set(numdf.metric):
            ax.axis("off"); continue
        d = numdf[numdf.metric == k]
        _bars(ax, d, conds, name, palette, "")
        ax.set_title(d["label"].iloc[0] + (" (higher is better)" if k == "pkt_pdr_last10" else " (lower is better)"), fontsize=9)
    f.suptitle(f"{phase}: mean and 95 % CI over seeds; {title_suffix}", fontsize=10)
    savefig(f, "fig_overview.png", None, "the four objectives of the guideline")

    for k in KEY_OBJ:
        if k not in set(numdf.metric):
            continue
        d = numdf[numdf.metric == k].copy()
        f, ax = plt.subplots(figsize=(max(6, 0.55 * len(d) + 2), 4.6))
        _bars(ax, d, conds, name, palette, d["label"].iloc[0])
        ax.set_title(f"{d['label'].iloc[0]} - {phase}", fontsize=10)
        savefig(f, FIG_NAME[k] + ".png", d.drop(columns=["label_condition"]), d["label"].iloc[0])

    for tag, bd, parts, ylab in (("energy", ebd, ENERGY_PARTS, "energy per run (J)"), ("comm", cbd, COMM_PARTS, "bytes per run")):
        lab = [l for _, l in parts if l in bd]
        if not lab or bd[lab].to_numpy().sum() == 0:
            continue
        f, ax = plt.subplots(figsize=(max(7, 0.6 * len(bd) + 3), 5))
        bottom = np.zeros(len(bd))
        cmap = plt.get_cmap("tab10")
        for i, l in enumerate(lab):
            ax.bar(range(len(bd)), bd[l].values, bottom=bottom, label=l, color=cmap(i % 10))
            bottom += bd[l].values
        ax.set_xticks(range(len(bd)))
        ax.set_xticklabels([name(c) for c in bd.condition], rotation=70, ha="right", fontsize=7)
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7, ncol=2)
        ax.set_title(f"{phase}: where the {'energy' if tag == 'energy' else 'communication'} goes", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        savefig(f, f"fig_{tag}_breakdown.png", bd, f"{tag} split by cost item (mean over seeds)")

    if pareto is not None and len(pareto) > 1:
        f, ax = plt.subplots(figsize=(8, 5.8))
        sc_ = ax.scatter(pareto["total_ctrl_all_bytes"].clip(lower=1e-3), pareto["total_energy_all_j"],     # already in kB
                         c=pareto["pkt_e2e_delay_ms_last10"], cmap="viridis_r", s=70,
                         edgecolor=["k" if p else "none" for p in pareto["pareto_optimal"]], linewidths=1.8)
        for c, r in pareto.iterrows():
            ax.annotate(name(c) + ("" if r["feasible_pdr"] else "  (PDR below floor)"),
                        (max(r["total_ctrl_all_bytes"], 1e-3), r["total_energy_all_j"]),
                        fontsize=6, xytext=(3, 3), textcoords="offset points", alpha=0.9 if r["feasible_pdr"] else 0.45)
        ax.set_xscale("log")
        ax.set_xlabel("control bytes: learning + beacon + SDN (kB, log)")
        ax.set_ylabel("total energy, all costs (J)")
        plt.colorbar(sc_, label="E2E delay (ms)")
        ax.set_title(f"{phase}: black ring = PDR-feasible and non-dominated (PDR floor {pareto['pdr_floor'].iloc[0]:.3f})", fontsize=8)
        ax.grid(alpha=0.3)
        savefig(f, "fig_pareto.png", pareto.reset_index(), "Pareto view under the PDR constraint")

    for col, ylab, fn in (("pkt_pdr", "PDR per episode", "fig_curves_pdr"), ("pkt_e2e_delay_ms", "E2E delay per episode (ms)", "fig_curves_delay")):
        cur = _episode_curves(runs, conds, col)
        if cur.empty:
            continue
        nc = len(conds)
        ncol = 4 if nc > 8 else 3 if nc > 4 else 2
        nr = int(np.ceil(nc / ncol))
        f, axs = plt.subplots(nr, ncol, figsize=(4.2 * ncol, 3.1 * nr), sharey=True, squeeze=False)
        for ax, c in zip(axs.ravel(), conds):
            d = cur[cur.condition == c]
            if d.empty:
                ax.axis("off"); continue
            ax.plot(d.episode, d["mean"], color=palette(c))
            ax.fill_between(d.episode, d.ci95_lo, d.ci95_hi, alpha=0.25, color=palette(c))
            ax.set_title(name(c), fontsize=8)
            ax.grid(alpha=0.3)
        for ax in axs.ravel()[nc:]:
            ax.axis("off")
        f.supxlabel("episode"); f.supylabel(ylab)
        savefig(f, fn + ".png", cur, ylab + " (mean and 95 % CI over seeds)")

    if sweep:   # {"label": "...", "values": {condition: x}}
        xs = sweep["values"]
        f, axs = plt.subplots(1, 4, figsize=(20, 4.2))
        parts = []
        for ax, k in zip(axs, KEY_OBJ):
            d = numdf[(numdf.metric == k) & numdf.condition.isin(xs)].copy()
            if d.empty:
                ax.axis("off"); continue
            d["x"] = d.condition.map(xs)
            d = d.sort_values("x")
            ax.plot(d.x, d["mean"], "o-", color="#C44E52")
            ax.fill_between(d.x, d.ci95_lo, d.ci95_hi, alpha=0.25, color="#C44E52")
            ax.set_xlabel(sweep["label"]); ax.set_title(d["label"].iloc[0], fontsize=9); ax.grid(alpha=0.3)
            parts.append(d)
        if parts:
            savefig(f, "fig_sweep.png", pd.concat(parts), f"objectives vs {sweep['label']}")
        else:
            plt.close(f)

    idx = [f"# Figures of {phase}", "", "| figure | numbers behind it | shows |", "|---|---|---|"] + [f"| `{a}` | `{b}` | {c} |" for a, b, c in index]
    idx += ["", f"Tables: `results/{phase}/_report/` (table_mean_ci, per_seed_metrics, tests_vs_reference, pareto, energy_breakdown, comm_breakdown, all_runs_summary).",
            f"Raw per-run data: `results/{phase}/<condition>/<run_id>/`."]
    (fig / "INDEX.md").write_text("\n".join(idx))
    print(f"[{phase}] report -> {out}   figures -> {fig}")
    return tab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--reference", default="proposed")
    ap.add_argument("--fig_root", default=str(ROOT / "figures"))
    a = ap.parse_args()
    export_study(a.phase, a.reference, fig_root=a.fig_root)

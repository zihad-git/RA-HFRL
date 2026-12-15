"""
RA-HFRL v10 - experiment registry.  Every study runs the SAME pipeline (hierarchical_train.py / packet_env.py, shared 6-16-1 DQN) with
ONE thing changed per condition, on identical seeds, and saves to results/study_<name>/<condition>/<run_id>/.
Default = 4 evaluation seeds (0-3).  Tuning uses the disjoint seeds >= 100 (scripts/tune_proposed.py).

 A  baseline_low|medium|high   proposed vs Flat DQN, DQN-without-FL, FedAvg-cloud, HierFAVG (Liu et al.), the 3 literature baselines
                               (Manogaran 2025, Suresh 2024, FedAda 2024), AODV-like, ETX, energy-aware ETX, min-hop, geographic, best-link, random
 B  ablation_medium|high       ABLATION STUDY: w/o CMI, critical events, TD-error, async, FL, adaptive FL, SDN, clustering, metadata,
                               target net, hop feature
    main | main_on_candidate   the 10-condition ablation + additive study (every_event / on_candidate training trigger)
 C  beacon                     what goes into the beacon (B1..B6) and beacon interval 0.25 / 0.5 / 0.75 / 1.0 s
 C' fl_update                  FL update interval: periodic 2/5/10/20 episodes vs adaptive thresholds, weight-refresh interval
 D  scaling_N30|N120|N240      network size 0.5x / 2x / 4x of the main 60-node network (the 60-node point is baseline_medium);
                               constant density, per-node load and simulated time; `--study scaling` runs all three, then
                               scripts/make_scaling_report.py builds the cross-N tables and figures (results/study_scaling/)
 E  cluster_cfg, ch_selection  C1 60/50, C2 70/40, C3 80/30 (+ hysteresis); threshold / capped / random / energy-only / link-aware CHs
 F  threshold, replay          CMI threshold sweep +/- critical events; uniform vs TD-top-k vs PER
 G  features, reward_weights   hop (H_i) vs link quality (RSSI) vs path cost ...; reward-weight sensitivity
    timing                     async vs sync pipeline, component timing

Every study writes (see docs/SIMULATION_GUIDE.md):
    results/study_<name>/<condition>/<run_id>/*.csv|json       raw data of every run
    results/study_<name>/_report/                              tables (mean/std/95% CI), tests, Pareto, per-metric CSV
    figures/study_<name>/*.png  +  figures/study_<name>/data/*.csv   every figure and the exact numbers behind it

    python3 scripts/run_studies.py --study baseline_medium            # 4 seeds
    python3 scripts/run_studies.py --study replay --seeds 5 --live --record_video
    python3 scripts/run_studies.py --study ablation_high --workers 4  # headless runs in parallel
    python3 scripts/run_studies.py --study all --quick                # smoke test
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pytorch"))
sys.path.insert(0, str(ROOT / "scripts"))
from hierarchical_train import run_hierarchical_training  # noqa: E402

RESULTS = ROOT / "results"
FIG = ROOT / "figures"
DEFAULT_SEEDS = 4

# ------------------------------------------------------------------ the PROPOSED method (= the defaults of run_hierarchical_training)
# Chosen on tuning seeds 100-102 only (docs/TUNING_LOG.md); evaluation uses seeds 0-3.  Listed explicitly so that a reader sees every setting.
BASE = dict(n_nodes=60, traffic_load="medium", episodes=40, steps_per_episode=200)
PACKET = dict(sdn_energy_max_j=3.0, packet_reward_weights=(0.3, 0.45, 0.1, 0.15), lr=3e-4,
              extra_feats=("hop",),                         # S_i = [Q, E, ETX, D, E_own, H]
              beacon_meta=("queue", "energy"), beacon_interval_s=0.5,       # only what cannot be measured locally rides on the beacon
              ch_selection="link_aware", max_chs=6, retier_every=5,
              threshold=0.02, critical_events=True, target_net=True,        # event-aware CMI, target-network TD error
              fl_mode="adaptive", fl_min_updates=300, fl_drift_thr=0.20, fl_deliver_drift_thr=0.10,
              async_round_len=300, count_fwd_delivery=True,
              epsilon=0.05, epsilon_min=0.01)
# parameters that matter to the NON-learning baselines (same radio / beacon model, same seeds)
BASELINE_ENV = dict(beacon_interval_s=PACKET["beacon_interval_s"])

NON_LEARNING = ["aodv_like", "etx_shortest", "energy_aware", "hopcount", "geographic", "best_link", "random"]
FLAT = dict(use_sdn=False, use_cmi=False, critical_events=False, replay_mode="uniform", pipeline_mode="sync")
NO_FL = dict(fl_mode="periodic", fedavg_round_episodes=10 ** 6)     # CHs train locally, models are never aggregated


# Three literature baselines, re-implemented INSIDE this simulator from the mechanisms described in the papers (docs/BASELINES_FROM_PAPERS.md).
# Everything the papers do not specify (network size, aggregation frequency, aggregation weight) is a documented assumption below.
LITERATURE = {
    # Every hyper-parameter the papers do not specify is kept IDENTICAL to the HierFAVG baseline (same 6-16-1 model, kappa1=10, kappa2=2,
    # same reward, features, replay, radio/energy model), so the only differences are the mechanisms the papers describe.
    #
    # Manogaran et al., Sensors 2025, 25, 3084: adaptive DOUBLE deep Q-learning routing + federated learning; clusters whose head is the node
    # with the highest residual energy; local agents aggregated by the intermediate (cluster-head) nodes.
    "manogaran_ddqn_fl": dict(learning_scheme="hierfavg", kappa1=10, kappa2=2, double_dqn=True,
                              ch_selection="energy_only_capped", cloud_trigger="pooled"),
    # Suresh et al., Measurement: Sensors 2024: federated deep RL routing; highest-energy cluster heads; the aggregating ("enhanced") nodes
    # update the global parameters with a damped step  theta <- theta + beta * (mean_i theta_i - theta);  plain DQN targets.
    "suresh_fdrl": dict(learning_scheme="hierfavg", kappa1=10, kappa2=2, server_lr=0.5,
                        ch_selection="energy_only_capped", cloud_trigger="pooled"),
    # FedAda (IEEE Trans. Services Computing 2024): hierarchical client-edge-cloud FL whose aggregation frequencies (p, q) are re-derived
    # during training from measured convergence statistics instead of being fixed like HierFAVG's.  Same clustering as HierFAVG.
    "fedada": dict(learning_scheme="hierfavg", kappa1=10, kappa2=2, fedada=True),
}
# sensitivity: the two routing papers use deeper networks than our 129-parameter model; a larger network also means larger FL messages
LITERATURE_H32 = {f"{k}_h32": dict(v, n_hidden=32) for k, v in LITERATURE.items() if k != "fedada"}
LITERATURE_NAMES = tuple(LITERATURE)


def learned_baselines():
    return {
        "proposed": dict(),
        "flat_dqn": dict(**FLAT, lr=1e-3),                  # every learning baseline got the better of lr in {1e-3, 3e-4} on the tuning seeds
        "dqn_wo_fl": dict(**NO_FL),
        "fedavg_cloud": dict(learning_scheme="fedavg_cloud", kappa1=10, kappa2=2),
        "hierfavg": dict(learning_scheme="hierfavg", kappa1=10, kappa2=2),
        "hierfavg_k5": dict(learning_scheme="hierfavg", kappa1=5, kappa2=2),
        "hierfavg_k20": dict(learning_scheme="hierfavg", kappa1=20, kappa2=2),
        **LITERATURE,
    }


def baseline_spec(load):
    return dict(reference="proposed", packet=True, load=load, conditions=learned_baselines(),
                baselines={p: dict(policy=p) for p in NON_LEARNING})


def literature_capacity_spec():
    """Sensitivity of the two routing-paper baselines to network size: the papers use deeper DQNs than our 129-parameter model."""
    return dict(reference="proposed", packet=True, load="medium", baselines={}, conditions={
        "proposed": dict(), "hierfavg": dict(learning_scheme="hierfavg", kappa1=10, kappa2=2),
        **{k: v for k, v in LITERATURE_H32.items()}})


def ablation_spec(load):
    return dict(reference="proposed", packet=True, load=load, baselines={}, conditions={
        "proposed": dict(),
        "wo_cmi": dict(use_cmi=False, critical_events=False),
        "wo_critical_events": dict(critical_events=False),
        "wo_td_error": dict(replay_mode="uniform"),
        "wo_async": dict(pipeline_mode="sync"),
        "wo_fl": dict(**NO_FL),
        "wo_adaptive_fl_periodic": dict(fl_mode="periodic", fedavg_round_episodes=2),
        "wo_sdn_random_ch": dict(ch_selection="random_capped"),
        "wo_clustering_flat": dict(**FLAT),
        "wo_metadata": dict(beacon_meta=()),
        "wo_target_net": dict(target_net=False),
        "wo_hop_feature": dict(extra_feats=()),
    })


def main_spec(load="medium"):
    """The 10-condition ablation + additive study (single component off / single component added to the naive baseline)."""
    naive = {**FLAT, **NO_FL}
    return dict(reference="full_ra_hfrl", packet=True, load=load, baselines={}, conditions={
        "full_ra_hfrl": dict(),
        "without_sdn": dict(use_sdn=False),
        "without_cmi": dict(use_cmi=False, critical_events=False),
        "without_td_error": dict(replay_mode="uniform"),
        "without_async": dict(pipeline_mode="sync"),
        "naive_baseline": dict(**naive),
        "add_cmi": dict(**{**naive, "use_cmi": True, "critical_events": True}),
        "add_td_error": dict(**{**naive, "replay_mode": "td_topk"}),
        "add_async": dict(**{**naive, "pipeline_mode": "async"}),
        "add_sdn": dict(**{**naive, "use_sdn": True}),
    })


def beacon_spec():
    return dict(reference="B2_queue_energy_1x", packet=True, load="medium", baselines={},
                sweep=dict(label="beacon interval (s)", values={"B2_interval_0.5x": 0.25, "B2_queue_energy_1x": 0.5,
                                                                 "B2_interval_1.5x": 0.75, "B2_interval_2x": 1.0}),
                conditions={
        "B1_no_metadata": dict(beacon_meta=()),                                         # existing beacon only; neighbour Q and E unknown
        "B2_queue_energy_1x": dict(),                                                   # +1 B queue, +1 B energy every 0.5 s  (proposed)
        "B3_queue_only": dict(beacon_meta=("queue",)),
        "B4_energy_only": dict(beacon_meta=("energy",)),
        "B5_queue_energy_delay": dict(beacon_meta=("queue", "energy", "delay")),        # delay is measurable locally -> wasted bytes?
        "B6_event_triggered": dict(beacon_trigger=True, beacon_interval_s=1.0),         # slow periodic + beacon when the queue moves >= 25 %
        "B2_interval_0.5x": dict(beacon_interval_s=0.25),
        "B2_interval_1.5x": dict(beacon_interval_s=0.75),
        "B2_interval_2x": dict(beacon_interval_s=1.0),
    })


def fl_update_spec():
    c = {f"periodic_{n}ep": dict(fl_mode="periodic", fedavg_round_episodes=n) for n in (2, 5, 10, 20)}
    c.update({
        "adaptive_default": dict(),
        "adaptive_strict": dict(fl_min_updates=600, fl_drift_thr=0.30, fl_deliver_drift_thr=0.20),
        "adaptive_lax": dict(fl_min_updates=100, fl_drift_thr=0.03, fl_deliver_drift_thr=0.02),
        "adaptive_deliver_always": dict(fl_deliver_drift_thr=0.0),
        "adaptive_refresh_100ev": dict(async_round_len=100),
        "adaptive_refresh_600ev": dict(async_round_len=600),
        "no_fl": dict(**NO_FL),
    })
    return dict(reference="adaptive_default", packet=True, load="medium", baselines={}, conditions=c,
                sweep=dict(label="periodic FedAvg interval (episodes)", values={f"periodic_{n}ep": n for n in (2, 5, 10, 20)}))


# ------------------------------------------------------------------------------------------------ network-size study
# The main experiments use 60 nodes (BASE).  The size study uses 0.5x / 1x / 2x / 4x of that network, so the 60-node point IS the main
# medium-load experiment (study baseline_medium, not simulated a second time).  Held constant at every N:
#   node density (area ~ N), per-node packet rate and traffic load (medium), simulated time per episode (steps_per_episode ~ N),
#   episodes, seeds, CH ratio (1 head per 10 nodes: max_chs ~ N), one central gateway, radio, energy model, reward, features, hyper-parameters,
#   and the condition settings of every method (identical to baseline_medium).   Only N, the area, the CH cap and the number of events change.
SCALE_NODES = (30, 60, 120, 240)
AREA_M = 400.0                                  # side of the 60-node area (= packet_env.AREA)


def scale_cfg(n):
    """The ONLY settings that change with the number of nodes N; {} for the main network (N = 60)."""
    n0 = BASE["n_nodes"]
    if n == n0:
        return {}
    return dict(n_nodes=n, area_size=AREA_M * (n / n0) ** 0.5, max_chs=max(3, int(round(PACKET["max_chs"] * n / n0))),
                steps_per_episode=int(round(BASE["steps_per_episode"] * n / n0)))


SCALING_FAMILIES = ("proposed", "flat_dqn", "hierfavg") + LITERATURE_NAMES
SCALING_NON_LEARNING = ("etx_shortest", "energy_aware", "aodv_like")
SCALING_STUDIES = [f"scaling_N{n}" for n in SCALE_NODES if n != BASE["n_nodes"]]


def scaling_phase(n):
    """results folder holding the size-N runs: the main medium-load study for N = 60, a dedicated study otherwise"""
    return "study_baseline_medium" if n == BASE["n_nodes"] else f"study_scaling_N{n}"


def scaling_spec(n):
    sc = scale_cfg(n)
    lb = learned_baselines()
    return dict(reference="proposed", packet=True, load="medium",
                conditions={k: {**lb[k], **sc} for k in SCALING_FAMILIES},
                baselines={p: dict(policy=p, **{k: v for k, v in sc.items() if k != "max_chs"}) for p in SCALING_NON_LEARNING})


def cluster_spec():
    conds = {}
    for tag, (e, c) in {"C1_60_50": (0.60, 0.50), "C2_70_40": (0.70, 0.40), "C3_80_30": (0.80, 0.30)}.items():
        conds[tag] = dict(sdn_energy_threshold=e, sdn_cpu_threshold=c, ch_selection="threshold")
        conds[tag + "_hyst"] = dict(sdn_energy_threshold=e, sdn_cpu_threshold=c, ch_selection="threshold", hysteresis=0.08)
        conds[tag + "_linkaware_hyst"] = dict(sdn_energy_threshold=e, sdn_cpu_threshold=c, hysteresis=0.08, incumbent_bonus=0.05)
    return dict(reference="C2_70_40", packet=True, load="medium", conditions=conds, baselines={})


def ch_selection_spec(cap):
    return dict(reference=f"link_aware{cap}", packet=True, load="medium", baselines={}, conditions={
        "flat_no_sdn": dict(use_sdn=False),
        "sdn_threshold": dict(ch_selection="threshold"),
        f"sdn_threshold_capped{cap}": dict(ch_selection="threshold_capped", max_chs=cap),
        f"random_capped{cap}": dict(ch_selection="random_capped", max_chs=cap),
        f"energy_only_capped{cap}": dict(ch_selection="energy_only_capped", max_chs=cap),
        f"link_aware{cap}": dict(ch_selection="link_aware", max_chs=cap),
        f"link_aware{cap}_hyst": dict(ch_selection="link_aware", max_chs=cap, hysteresis=0.08, incumbent_bonus=0.05),
        "link_aware3": dict(ch_selection="link_aware", max_chs=3),
        "link_aware10": dict(ch_selection="link_aware", max_chs=10),
    })


def threshold_spec():
    conds = {"th0.0": dict(use_cmi=False, critical_events=False)}
    TH = (0.005, 0.01, 0.02, 0.04, 0.08)
    for t in TH:
        conds[f"th{t}_crit"] = dict(threshold=t, critical_events=True)
        conds[f"th{t}_nocrit"] = dict(threshold=t, critical_events=False)
    return dict(reference="th0.02_crit", packet=True, load="medium", conditions=conds, baselines={},
                sweep=dict(label="CMI threshold", values={f"th{t}_crit": t for t in TH}))


def replay_spec():
    return dict(reference="sdn_td_topk", packet=True, load="medium", baselines={}, conditions={
        "sdn_uniform": dict(replay_mode="uniform"),
        "sdn_td_topk": dict(replay_mode="td_topk"),
        "sdn_per": dict(replay_mode="per"),
        "flat_uniform": dict(use_sdn=False, replay_mode="uniform"),
        "flat_td_topk": dict(use_sdn=False, replay_mode="td_topk"),
        "flat_per": dict(use_sdn=False, replay_mode="per"),
    })


def features_spec():
    """Input features.  Hop distance H_i travels in the existing beacon header (0 extra bytes); link quality (RSSI) is measured locally.
    The comparison shows whether H_i earns its place and whether link quality is an equivalent zero-cost alternative."""
    return dict(reference="hop", packet=True, load="medium", baselines={}, conditions={
        "base5_local_only": dict(extra_feats=()),
        "hop": dict(),
        "link_quality_rssi": dict(extra_feats=("rssi",)),
        "hop_and_rssi": dict(extra_feats=("hop", "rssi")),
        "path_cost": dict(extra_feats=("pcost",)),
        "hop_cong": dict(extra_feats=("hop", "cong")),
        "hop_cong_continuous_reward": dict(extra_feats=("hop", "cong"), cont_congestion=True),
        "hop_cong_sdn_push": dict(extra_feats=("hop", "cong"), sdn_push_interval_s=1.0),
    })


def reward_spec():
    return dict(reference="default", packet=True, load="medium", baselines={}, conditions={
        "default": dict(),
        "delay_heavy": dict(packet_reward_weights=(0.2, 0.6, 0.1, 0.1)),
        "energy_heavy": dict(packet_reward_weights=(0.5, 0.25, 0.1, 0.15)),
        "congestion_heavy": dict(packet_reward_weights=(0.25, 0.35, 0.1, 0.30)),
        "balanced": dict(packet_reward_weights=(0.25, 0.25, 0.25, 0.25)),
    })


def timing_spec():
    return dict(reference="async_full", packet=True, load="medium", baselines={}, conditions={
        "async_full": dict(pipeline_mode="async"),
        "sync_full": dict(pipeline_mode="sync"),
        "naive_sync_flat": dict(**FLAT),
    })


def runs_per_seed(name, cap=6):
    sp = studies(cap)[name]
    return len(sp["conditions"]) + len(sp.get("baselines", {}))


def studies(cap=6):
    return {
        "baseline_low": baseline_spec("low"), "baseline_medium": baseline_spec("medium"), "baseline_high": baseline_spec("high"),
        "ablation_medium": ablation_spec("medium"), "ablation_high": ablation_spec("high"),
        "main": main_spec(), "main_on_candidate": main_spec(),
        "beacon": beacon_spec(), "fl_update": fl_update_spec(), "cluster_cfg": cluster_spec(),
        **{f"scaling_N{n}": scaling_spec(n) for n in SCALE_NODES if n != BASE["n_nodes"]},
        "ch_selection": ch_selection_spec(cap), "threshold": threshold_spec(), "replay": replay_spec(),
        "features": features_spec(), "reward_weights": reward_spec(), "timing": timing_spec(),
        "literature_capacity": literature_capacity_spec(),
    }


# --------------------------------------------------------------------------------------------- execution
def _done(phase, cond, seed):
    """True when a COMPLETED run of this (condition, seed) already exists  ->  a killed study resumes where it stopped."""
    base = RESULTS / phase / cond
    for d in (base.iterdir() if base.exists() else []):
        try:
            if (d / "summary.json").exists() and int(json.load(open(d / "config.json")).get("seed", -1)) == seed:
                return True
        except Exception:
            pass
    return False


def _job(a):
    kind, phase, cond, seed, cfg, quick = a
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    if kind == "learn":
        cb = cfg.pop("_cb", None)
        run_hierarchical_training(seed=seed, phase=f"{phase}/{cond}", extra_tag=cond, live_callback=cb, **cfg)
    else:
        from packet_env import run_packet_baseline
        pol = cfg.pop("policy")
        run_packet_baseline(pol, seed=seed, phase=f"{phase}/{cond}", extra_tag=cond, **cfg)
    return cond, seed


def run_study(name, seeds, cap, train_trigger, quick, live=False, record=False, live_every=2, live_seeds=0, workers=1, force=False, only=()):
    spec = studies(cap)[name]
    phase = f"study_{name}" + ("_quick" if quick else "")     # smoke tests never mix with real results (they used to share the folder)
    if name == "main_on_candidate":
        train_trigger = "on_candidate"       # the only difference to `main`
    packet = spec.get("packet", False)
    t0 = time.time()
    dash = None
    if live or record:     # 12-panel live dashboard (pytorch/live_dashboard.py)
        from live_dashboard import LiveDashboard
        (FIG / phase).mkdir(parents=True, exist_ok=True)
        dash = LiveDashboard(n_nodes=BASE["n_nodes"], live=live,
                             record_path=(FIG / phase / "live_training.mp4") if record else None,
                             data_dir=FIG / phase / "live_dashboard_data")
    jobs = []
    for cond, kw in spec["conditions"].items():
        if only and cond not in only:
            continue
        for seed in range(seeds):
            if not force and not quick and _done(phase, cond, seed):
                continue
            cfg = {**BASE, "train_trigger": train_trigger}
            if packet:
                cfg.update(PACKET, traffic_load=spec["load"])
            cfg.update(kw)
            if quick:
                cfg.update(episodes=6, steps_per_episode=60)
                if cfg.get("n_nodes", 60) > 60:
                    cfg.update(n_nodes=100 if cfg["n_nodes"] > 100 else cfg["n_nodes"])
            jobs.append(("learn", phase, cond, seed, cfg, quick))
    for cond, kw in spec.get("baselines", {}).items():
        if only and cond not in only:
            continue
        for seed in range(seeds):
            if not force and not quick and _done(phase, cond, seed):
                continue
            cfg = dict(n_nodes=BASE["n_nodes"], traffic_load=spec["load"], episodes=6 if quick else BASE["episodes"],
                       steps_per_episode=60 if quick else BASE["steps_per_episode"],
                       energy_max_j=PACKET["sdn_energy_max_j"], **BASELINE_ENV)
            cfg.update(kw)
            if quick:
                cfg.update(steps_per_episode=60)
            jobs.append(("base", phase, cond, seed, cfg, quick))
    print(f"[{name}] {len(jobs)} runs to do ({len(spec['conditions'])} learned + {len(spec.get('baselines', {}))} baseline conditions x {seeds} seeds)", flush=True)

    if dash is None and workers > 1 and jobs:
        with mp.get_context("fork").Pool(workers) as pool:
            for i, (c, s) in enumerate(pool.imap_unordered(_job, jobs), 1):
                print(f"  [{i}/{len(jobs)}] {c} seed {s} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            kind, ph, cond, seed, cfg, q = j
            if dash is not None and kind == "learn":
                if live_seeds == 0 or seed < live_seeds:
                    dash.set_context(f"Study {name}: {cond}  -  seed {seed}")

                    def cb(st, _d=dash):
                        if st["episode"] % live_every == 0 or st["episode"] == st["episodes"] - 1:
                            _d.update(st)
                    cfg["_cb"] = cb
                else:
                    dash.set_context(f"Study {name}: {cond}  -  seed {seed}  (running headless, not drawn)")
                    dash.refresh()
            _job((kind, ph, cond, seed, cfg, q))
            print(f"  [{i}/{len(jobs)}] {cond} seed {seed} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if dash is not None:
        dash.close()
    print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min -> results/{phase}/", flush=True)
    import make_guideline_results
    order = list(spec["conditions"]) + list(spec.get("baselines", {}))
    make_guideline_results.export_study(phase, spec["reference"], order=order, sweep=spec.get("sweep"), fig_root=str(FIG))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="all", help="a study name (or comma list) from the top of this file, or 'all'")
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="number of evaluation seeds (0..seeds-1); default 4")
    ap.add_argument("--cap", type=int, default=6, help="CH cap used by the capped / link-aware variants")
    ap.add_argument("--train_trigger", default="every_event", choices=["every_event", "on_candidate"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 6 episodes x 60 events")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes for headless runs (ignored with --live / --record_video)")
    ap.add_argument("--force", action="store_true", help="re-run finished (condition, seed) pairs instead of resuming")
    ap.add_argument("--live", action="store_true", help="open the live dashboard window")
    ap.add_argument("--record_video", action="store_true", help="record the dashboard to figures/study_<name>/live_training.mp4")
    ap.add_argument("--live_every", type=int, default=2)
    ap.add_argument("--live_seeds", type=int, default=0, help="draw only the first N seeds per condition (0 = all)")
    ap.add_argument("--conditions", default="", help="comma list: run ONLY these conditions of the study (finished runs of the others are kept and "
                                                      "still appear in the report); 'literature' = the 3 literature baselines")
    a = ap.parse_args()
    only = tuple(LITERATURE_NAMES if a.conditions == "literature" else [c for c in a.conditions.split(",") if c])
    reg = studies(a.cap)
    names = list(reg) if a.study == "all" else a.study.split(",")
    names = [x for n in names for x in (SCALING_STUDIES if n == "scaling" else [n])]      # `scaling` = every network size except the main 60
    for n in names:
        if n not in reg:
            sys.exit(f"unknown study {n}; choose from: {', '.join(reg)}")
    for n in names:
        run_study(n, a.seeds, a.cap, a.train_trigger, a.quick, a.live, a.record_video, a.live_every, a.live_seeds, a.workers, a.force, only)
    if not a.quick and any(n in SCALING_STUDIES for n in names):
        import make_scaling_report
        make_scaling_report.main()

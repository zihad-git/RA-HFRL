"""
Tuning of the PROPOSED method on SEPARATE tuning seeds (>= 100) - never on the evaluation seeds 0..3 that the paper tables
use, so the reported results are not tuned on the data they are reported on.  Packet-level simulator, medium load by default.
Raw runs: results/tuning/<grid>_<cond>/<run>/ ; table of means: results/tuning/_tuning_summary_<grid>.csv (+ per-seed rows).
(How the shipped configuration was chosen is in docs/TUNING_LOG.md.)

    python3 scripts/tune_proposed.py --grid fl         --seeds 3     # adaptive-FL thresholds vs periodic FedAvg
    python3 scripts/tune_proposed.py --grid learning   --seeds 3     # learning rate, discount, exploration
    python3 scripts/tune_proposed.py --grid threshold  --seeds 3     # CMI threshold, critical events
    python3 scripts/tune_proposed.py --grid features   --seeds 3     # hop distance vs link quality (RSSI) vs path cost
    python3 scripts/tune_proposed.py --grid beacon     --seeds 3     # beacon interval / metadata
    python3 scripts/tune_proposed.py --grid fl --only adaptive_default,periodic_2ep
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pytorch"))
sys.path.insert(0, str(ROOT / "scripts"))
from hierarchical_train import run_hierarchical_training  # noqa: E402
from run_studies import BASE, PACKET  # noqa: E402

GRIDS = {
    "fl": {"adaptive_default": dict(),
           "adaptive_lax": dict(fl_min_updates=100, fl_drift_thr=0.03, fl_deliver_drift_thr=0.02),
           "adaptive_strict": dict(fl_min_updates=600, fl_drift_thr=0.30, fl_deliver_drift_thr=0.20),
           "adaptive_300_0.10_0.05": dict(fl_min_updates=300, fl_drift_thr=0.10, fl_deliver_drift_thr=0.05),
           "periodic_2ep": dict(fl_mode="periodic", fedavg_round_episodes=2),
           "periodic_10ep": dict(fl_mode="periodic", fedavg_round_episodes=10),
           "no_fl": dict(fl_mode="periodic", fedavg_round_episodes=10 ** 6)},
    "learning": {"lr3e-4": dict(), "lr1e-3": dict(lr=1e-3), "lr1e-4": dict(lr=1e-4),
                 "gamma0.8": dict(gamma=0.8), "gamma0.5": dict(gamma=0.5),
                 "eps0.02": dict(epsilon=0.02, epsilon_min=0.005), "eps0.15": dict(epsilon=0.15, epsilon_min=0.02)},
    "threshold": {**{f"thr{t}": dict(threshold=t) for t in (0.01, 0.02, 0.04)},
                  "thr0.02_nocrit": dict(threshold=0.02, critical_events=False),
                  "thr0.02_crit25": dict(threshold=0.02, critical_keep_prob=0.25)},
    "features": {"base5_local_only": dict(extra_feats=()), "hop": dict(extra_feats=("hop",)),
                 "rssi": dict(extra_feats=("rssi",)), "hop_rssi": dict(extra_feats=("hop", "rssi")),
                 "pcost": dict(extra_feats=("pcost",))},
    "beacon": {"bi0.25": dict(beacon_interval_s=0.25), "bi0.5": dict(), "bi0.75": dict(beacon_interval_s=0.75),
               "bi1.0": dict(beacon_interval_s=1.0), "no_meta": dict(beacon_meta=()),
               "triggered": dict(beacon_trigger=True, beacon_interval_s=1.0)},
}
KEYS = ["pkt_pdr_last10", "pkt_e2e_delay_ms_last10", "total_energy_all_j", "total_ctrl_all_bytes", "fl_total_bytes",
        "n_fl_rounds", "pct_stage1_retained", "pkt_loop_events"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="fl", choices=list(GRIDS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first_seed", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=BASE["episodes"])
    ap.add_argument("--load", default="medium")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.first_seed < 100:
        sys.exit("tuning seeds must be >= 100 (the evaluation seeds 0..3 are never used for tuning)")
    rows = []
    for name, kw in GRIDS[a.grid].items():
        if a.only and name not in a.only.split(","):
            continue
        for sd in range(a.first_seed, a.first_seed + a.seeds):
            cfg = {**BASE, **PACKET, "traffic_load": a.load, **kw, "episodes": a.episodes}
            s, _ = run_hierarchical_training(seed=sd, phase=f"tuning/{a.grid}_{name}", extra_tag=name, **cfg)
            rows.append(dict(cond=name, seed=sd, **{k: s.get(k) for k in KEYS}))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"_tuning_per_seed_{a.grid}.csv", index=False)
    m = df.groupby("cond", sort=False).mean(numeric_only=True).drop(columns="seed")
    m.to_csv(out / f"_tuning_summary_{a.grid}.csv")
    print(m.round(4).to_string())

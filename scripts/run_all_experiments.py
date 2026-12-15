"""
ONE command that runs every experiment of the thesis, in order, then bundles all results, figures and figure data.

    python3 scripts/run_all_experiments.py --live          # with the live dashboard + videos
    python3 scripts/run_all_experiments.py                 # headless (much faster)
    python3 scripts/run_all_experiments.py --workers 4     # headless AND parallel (use the cores you have)
    python3 scripts/run_all_experiments.py --quick         # smoke test of the whole chain (minutes)

DEFAULT = 4 evaluation seeds (0-3) for EVERY step.   Tuning uses the disjoint seeds >= 100 (scripts/tune_proposed.py).

Steps (all packet-level, shared 6-16-1 DQN; each saves to results/study_<step>/ and figures/study_<step>/):
  baseline_low|medium|high   A  proposed vs Flat DQN / DQN-without-FL / FedAvg-cloud / HierFAVG (Liu et al.) /
                                the 3 LITERATURE baselines (Manogaran 2025, Suresh 2024, FedAda 2024) /
                                AODV-like / ETX / energy-aware / min-hop / geographic / best-link / random
  ablation_medium|high       B  ABLATION STUDY (w/o CMI, critical events, TD-error, async, FL, adaptive FL, SDN, clustering, metadata, ...)
  main                       10-condition ablation + additive study (every_event training trigger)
  main_on_candidate          the same with --train_trigger on_candidate          (only with --with_on_candidate)
  beacon                     C  what goes into the beacon, 1x / 1.5x / 2x interval
  fl_update                  C' FL update interval: periodic vs adaptive aggregation
  scaling_N30|N120|N240      D  NETWORK SIZE 0.5x / 2x / 4x of the main 60-node network (the 60-node point is baseline_medium, not repeated);
                                density, per-node load, simulated time and CH ratio constant
  scaling                       cross-N tables + figures (no simulation): per-node energy / control bytes, paired tests at the same N
  cluster_cfg, ch_selection  E  C1 60/50, C2 70/40, C3 80/30 (+ hysteresis); CH selection rules
  threshold, replay          F  CMI threshold +/- critical events; replay selection
  features, reward_weights   G  hop (H_i) vs link quality vs path cost ...; reward weights
  timing                     async vs sync pipeline
  literature_capacity        sensitivity: the Manogaran / Suresh-style baselines with a 2x larger network (6-32-1)
  bundle                     collect_paper_data.py -> paper_data_bundle/ (+ .zip): every table, figure and figure-data file, organised

It is a fixed list of steps, NOT a loop: each step runs once, in this order, then the script ends.
RESUME: finished (condition, seed) runs are never repeated, a step whose results are complete is SKIPPED, so re-running
the command after an interruption continues where it stopped.  --force re-runs everything,
--skip a,b skips steps, --only a,b runs just those, --dry_run prints the plan.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "pytorch"))
PY = sys.executable
ALL_STEPS = ["baseline_low", "baseline_medium", "baseline_high", "ablation_medium", "ablation_high", "main", "main_on_candidate",
             "beacon", "fl_update", "scaling_N30", "scaling_N120", "scaling_N240", "scaling", "cluster_cfg", "ch_selection", "threshold", "replay", "features", "reward_weights",
             "timing", "literature_capacity", "bundle"]
NO_SIMULATION = ("bundle", "scaling")                  # these steps only read finished runs
PHASE = {s: f"study_{s}" for s in ALL_STEPS if s not in NO_SIMULATION}


def n_conditions(step):
    from run_studies import runs_per_seed
    return runs_per_seed(step)


def finished_runs(step):
    return len(list((ROOT / "results" / PHASE[step]).glob("*/*/summary.json")))


def is_complete(step, seeds):
    return finished_runs(step) >= n_conditions(step) * seeds


def run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    print(f"-> exit {r.returncode} in {(time.time() - t) / 60:.1f} min", flush=True)
    if r.returncode != 0:
        sys.exit(f"step failed: {' '.join(cmd)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4, help="evaluation seeds per condition (default 4)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes for headless packet-level runs")
    ap.add_argument("--live", action="store_true", help="live dashboard window + video for every experiment (runs sequentially)")
    ap.add_argument("--live_seeds", type=int, default=1,
                    help="with --live: draw the dashboard for the first N seeds of each condition (0 = every seed, much slower)")
    ap.add_argument("--live_every", type=int, default=2, help="with --live: draw every N-th episode")
    ap.add_argument("--with_on_candidate", action="store_true", help="also run the main ablation with --train_trigger on_candidate")
    ap.add_argument("--skip", default="", help="comma list of steps to skip")
    ap.add_argument("--only", default="", help="comma list of steps to run (others skipped)")
    ap.add_argument("--force", action="store_true", help="re-run steps even if their results are complete")
    ap.add_argument("--dry_run", action="store_true", help="print the plan and exit")
    ap.add_argument("--quick", action="store_true", help="smoke test of the whole chain")
    a = ap.parse_args()

    seeds = 2 if a.quick else a.seeds
    seeds_of = lambda st: seeds
    steps = [s for s in ALL_STEPS if s != "main_on_candidate" or a.with_on_candidate]
    if a.only:
        steps = [s for s in steps if s in set(a.only.split(","))]
    steps = [s for s in steps if s not in set(a.skip.split(","))]
    lv = ["--live", "--record_video", "--live_seeds", str(a.live_seeds), "--live_every", str(a.live_every)] if a.live else []

    plan = []
    for s in steps:
        if s in NO_SIMULATION:
            plan.append((s, "RUN", None))
        elif not a.force and not a.quick and is_complete(s, seeds_of(s)):
            plan.append((s, "SKIP (already complete: "
                         f"{finished_runs(s)}/{n_conditions(s) * seeds_of(s)} runs)", None))
        else:
            plan.append((s, "RUN", None))
    print("PLAN:")
    for s, st, _ in plan:
        print(f"  {s:16s} {st}")
    if a.dry_run:
        sys.exit(0)

    for s, st, _ in plan:
        if st != "RUN":
            continue
        if s == "bundle":
            run([PY, "scripts/collect_paper_data.py"])
        elif s == "scaling":
            if not a.quick:
                run([PY, "scripts/make_scaling_report.py"])
        else:
            run([PY, "scripts/run_studies.py", "--study", s, "--seeds", str(seeds_of(s)), "--workers", str(a.workers)]
                + (["--quick"] if a.quick else []) + (["--force"] if a.force else []) + lv)
    print("\nALL REQUESTED STEPS FINISHED. Bundle: paper_data_bundle/ and paper_data_bundle.zip")

"""
Run ONLY the three literature baselines (Manogaran et al. 2025, Suresh et al. 2024, FedAda 2024) and merge them into the existing
baseline studies.  Everything you already simulated (proposed, Flat DQN, FedAvg-cloud, HierFAVG, AODV-like, ETX ...) is kept and NOT re-run:
finished (condition, seed) runs are skipped, only the new conditions are simulated.  Afterwards the tables / figures of each study are re-drawn
with the new baselines included and the paper-data bundle is rebuilt.

    python3 scripts/run_literature_baselines.py                      # baseline_low / medium / high, 4 seeds
    python3 scripts/run_literature_baselines.py --workers 4          # faster (headless)
    python3 scripts/run_literature_baselines.py --studies baseline_medium --seeds 4
    python3 scripts/run_literature_baselines.py --scalability        # also run the network-size study N = 30 / 120 / 240 (all methods; N = 60 is baseline_medium)
    python3 scripts/run_literature_baselines.py --capacity           # also the larger-network (6-32-1) sensitivity study
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    print(f"-> exit {r.returncode} in {(time.time() - t) / 60:.1f} min", flush=True)
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", default="baseline_low,baseline_medium,baseline_high")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--record_video", action="store_true")
    ap.add_argument("--scalability", "--scaling", dest="scaling", action="store_true",
                    help="also run the network-size study N = 30, 120, 240 (ALL methods, 27 runs per seed; finished runs are skipped; "
                         "N = 60 is baseline_medium) and build its cross-N report")
    ap.add_argument("--capacity", action="store_true", help="also run the larger-network (6-32-1) sensitivity study of the two routing-paper baselines")
    ap.add_argument("--quick", action="store_true", help="smoke test only (6 episodes) - never use its numbers")
    a = ap.parse_args()
    studies = [s for s in a.studies.split(",") if s]
    if a.scaling:
        studies += ["scaling_N30", "scaling_N120", "scaling_N240"]
    for st in studies:
        cmd = [sys.executable, "scripts/run_studies.py", "--study", st, "--seeds", str(a.seeds), "--workers", str(a.workers)]
        if not st.startswith("scaling_N"):                       # the network-size studies are new: they need every method, not only the 3 baselines
            cmd += ["--conditions", "literature"]
        cmd += ["--live"] * a.live + ["--record_video"] * a.record_video + ["--quick"] * a.quick
        run(cmd)
    if a.capacity:
        cmd = [sys.executable, "scripts/run_studies.py", "--study", "literature_capacity", "--seeds", str(a.seeds), "--workers", str(a.workers)]
        run(cmd + ["--quick"] * a.quick)
    if a.scaling and not a.quick:
        run([sys.executable, "scripts/make_scaling_report.py"])
    if a.quick:
        print("\nDONE (smoke test: results are in results/study_*_quick/, nothing is bundled and none of these numbers may be used).")
        sys.exit(0)
    run([sys.executable, "scripts/collect_paper_data.py"])
    print("\nDONE. New baselines are in results/study_baseline_*/ and figures/study_baseline_*/ ; bundle: paper_data_bundle/")

"""
Collect every table, figure and plotted-data CSV into ONE organised folder (nothing is recomputed, files are only copied):

  paper_data_bundle/
      MANIFEST.md                     what is where, per study
      headline_all_studies.csv        PDR / delay / total energy (ALL costs) / control bytes of every condition of every study (mean, 95 % CI)
      <study>/tables/                 results/<study>/_report/*   (mean +/- CI tables, per-seed numbers, paired tests, Pareto, breakdowns)
      <study>/figures/                figures/<study>/*.png
      <study>/figure_data/            figures/<study>/data/*.csv  (the exact numbers behind every figure)
  paper_data_bundle.zip               the same, zipped (send / back up this)

Raw per-run results always stay in results/<study>/<condition>/<run_id>/ (config.json, summary.json, episode_metrics.csv, ...).
    python3 scripts/collect_paper_data.py
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, OUT = ROOT / "results", ROOT / "figures", ROOT / "paper_data_bundle"
KEYS = ["pkt_pdr_last10", "pkt_e2e_delay_ms_last10", "total_energy_all_j", "total_ctrl_all_bytes", "fl_total_bytes"]


def main():
    import run_studies
    known = {"study_" + n for n in run_studies.studies()} | {"study_scaling"}
    found = sorted(p.name for p in RES.iterdir() if p.is_dir() and (p / "_report").exists() and not p.name.endswith("_quick")) if RES.exists() else []
    studies = [x for x in found if x in known]                                   # smoke tests (*_quick) are not results
    for x in found:
        if x not in known:
            print(f"note: results/{x} belongs to a study that no longer exists in this version (e.g. the old 25/50/100/200 `scalability`) - not bundled")
    if not studies:
        sys.exit("No result tables found in results/*/_report - run an experiment first (python3 scripts/run_all_experiments.py).")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    lines = ["# RA-HFRL paper-data bundle", "",
             "* `headline_all_studies.csv` - the four objectives (PDR, latency, total energy with ALL costs, control bytes) for every condition of every study.",
             "* `<study>/tables/` - mean/std/95 % CI table (csv, md, tex), per-seed numbers, paired tests vs the reference (Holm), PDR-constrained Pareto, "
             "energy and communication breakdowns, all runs.",
             "* `<study>/figures/` - PNG figures; `<study>/figure_data/` - the numbers each figure was drawn from (same file stem).",
             "* Raw per-run data (config, summary, per-episode metrics, per-node stats, routing events, ...): `results/<study>/<condition>/<run_id>/`.", ""]
    head = []
    for s in studies:
        dst = OUT / s
        (dst / "tables").mkdir(parents=True)
        for f in (RES / s / "_report").iterdir():
            if f.is_file():
                shutil.copy2(f, dst / "tables" / f.name)
        fd = FIG / s
        if fd.exists():
            (dst / "figures").mkdir(exist_ok=True)
            for f in list(fd.glob("*.png")) + list(fd.glob("*.md")) + list(fd.glob("*.mp4")) + list(fd.glob("*.gif")):
                shutil.copy2(f, dst / "figures" / f.name)
            if (fd / "data").exists():
                (dst / "figure_data").mkdir(exist_ok=True)
                for f in (fd / "data").iterdir():
                    if f.is_file():
                        shutil.copy2(f, dst / "figure_data" / f.name)
        m = FIG / s / "data" / "metrics_mean_std_ci.csv"
        if m.exists():
            d = pd.read_csv(m)
            d = d[d.metric.isin(KEYS)].assign(study=s)
            head.append(d[["study", "condition", "metric", "mean", "std", "ci95_lo", "ci95_hi", "n"]])
        lines.append(f"## {s}")
        for sub in ("tables", "figures", "figure_data"):
            d = dst / sub
            if d.exists():
                lines.append(f"- `{sub}/` ({len(list(d.iterdir()))} files)")
        lines.append("")
    if head:
        pd.concat(head).to_csv(OUT / "headline_all_studies.csv", index=False)
    extra = FIG / "live_dashboard_data"
    if extra.exists():
        shutil.copytree(extra, OUT / "live_dashboard_data")
        lines.append("## live_dashboard_data\n- per-episode numbers behind the live dashboard\n")
    (OUT / "MANIFEST.md").write_text("\n".join(lines))
    shutil.make_archive(str(ROOT / "paper_data_bundle"), "zip", OUT)
    print(f"bundle -> {OUT}  and  {ROOT / 'paper_data_bundle.zip'}")


if __name__ == "__main__":
    main()

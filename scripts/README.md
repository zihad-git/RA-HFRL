# scripts/

| script | use |
|---|---|
| `run_all_experiments.py` | **one command for every experiment** (21 steps, 4 seeds, resumable). `--live`, `--workers N`, `--only`, `--skip`, `--force`, `--with_on_candidate`, `--dry_run`, `--quick` |
| `run_literature_baselines.py` | **only the 3 literature baselines** (Manogaran 2025, Suresh 2024, FedAda 2024) in `baseline_low/medium/high`; keeps every existing run, re-draws the reports, rebuilds the bundle. `--workers N`, `--studies a,b`, `--scalability` (the new network-size study, all methods), `--capacity`, `--quick` |
| `run_studies.py` | the experiment registry and the runner of a single study: `--study <name> --seeds N [--live --record_video] [--workers N] [--conditions c1,c2 | literature]` (`--quick` smoke runs go to `study_<name>_quick/`) |
| `make_scaling_report.py` | cross-N report of the network-size study (N = 30 / 60 / 120 / 240; the 60-node point is `baseline_medium`): per-node metrics, paired tests of every method vs the proposed method at the same N, `fig_scaling.png`, `settings_by_N.csv`. Called automatically by `run_studies.py --study scaling` |
| `make_guideline_results.py` | tables + figures + figure data of one study from its saved runs (called automatically): `--phase study_<name> --reference <condition>` |
| `collect_paper_data.py` | copies all tables, figures and figure data into `paper_data_bundle/` (+ `.zip`) with `MANIFEST.md` and `headline_all_studies.csv` |
| `tune_proposed.py` | tuning on seeds >= 100 only (`--grid fl|learning|threshold|features|beacon`) |
| `verify_fairness.py` | which settings differ from the reference, same seeds and topology per seed: `--phase study_<name> --reference <condition>` |
| `result_io.py` | shared helpers that read saved results (no simulation) |
| `stitch_video.py` | rebuild an MP4 from saved dashboard frames after an interrupted `--live` run |
| `plot_live_dashboard_offline.py` | redraw the dashboard of one finished run from its CSVs |
| `animate_topology.py`, `export_netanim.py`, `plot_topology_from_netanim.py` | optional topology animations from a run (NetAnim-style XML trace) |

Full instructions: `docs/SIMULATION_GUIDE.md`.

# RA-HFRL v10 - how to simulate the project

Everything runs in the **packet-level Python simulator** (`pytorch/packet_env.py`): 60 nodes, 400 x 400 m, 3 J batteries, first-order radio,
4 MAC attempts, queues, beacons, SDN reports, FL traffic. No NS-3 and no extra services are needed.
**Nothing in this package has been simulated for you** - every number you will report comes from your own run of the commands below.

---------------------------------------------------------------------------------------------------------------------

## 1. One-time setup (WSL)

```bash
cd /mnt/f/Thesis_work/RA-HFRL                 # the unzipped project
source ../RA-HFRL-env/bin/activate            # your existing virtual environment
pip install -r requirements.txt               # torch, numpy, pandas, scipy, matplotlib   (ffmpeg: sudo apt install ffmpeg, only for videos)
```

## 2. Check the installation (about 90 seconds, 35 tests)

```bash
cd tests && python3 test_sanity.py && cd ..
```

All 35 lines must say `PASS`. The tests run small simulations in a temporary folder and delete it again, so they leave nothing behind.

## 3. Clean old results (only for a from-scratch run - skip this if you already have results, see section 4b)

Figures are now stored **per study** in `figures/study_<name>/`, so the old pattern `figures/*.png` no longer matches them. Use:

```bash
rm -rf results figures paper_data_bundle paper_data_bundle.zip
mkdir figures
```

## 4. Run everything (your workflow, unchanged commands)

```bash
python3 scripts/run_all_experiments.py --live                          # 21 steps, 4 seeds (0-3), live dashboards + videos
python3 scripts/run_all_experiments.py --with_on_candidate              # adds the main ablation with the on_candidate training trigger
python3 scripts/run_all_experiments.py --with_on_candidate --force      # re-runs everything even when results already exist
python3 scripts/run_studies.py --study replay    --seeds 5 --live --record_video
python3 scripts/run_studies.py --study threshold --seeds 5 --live --record_video
```

Useful flags of `run_all_experiments.py`:

| flag | meaning |
|---|---|
| `--seeds N` | evaluation seeds per condition (default **4** = seeds 0, 1, 2, 3) |
| `--workers N` | run the headless runs on N processes (omit `--live` for this; live drawing is sequential). `--workers 4` is about 3x faster |
| `--live`, `--live_seeds N`, `--live_every N` | live dashboard window + `live_training.mp4` for every experiment (first N seeds, every N-th episode) |
| `--only a,b` / `--skip a,b` | run / skip named steps, e.g. `--only baseline_medium,main` |
| `--force` | ignore "already complete" and re-run |
| `--dry_run` | print the plan and exit |
| `--quick` | smoke test of the whole chain in about 3 minutes (6 episodes, 2 seeds), saved in `study_<name>_quick/` folders - **never use its numbers** |

The run **resumes**: finished runs are detected and skipped, so you can stop with Ctrl+C and start the same command again.
If no window can be opened in WSL, start with `MPLBACKEND=Agg python3 ...` - the dashboard frames and the video are still written.

### What the steps are (724 runs with 4 seeds, 764 with `--with_on_candidate`; a medium-load run takes about 15 s on one core of the machine this was developed on, so up to roughly 3-4 h on one core and up to about 1 h with `--workers 4` - estimates, `--live` adds drawing time)

| step | question it answers | conditions |
|---|---|---|
| `baseline_low`, `baseline_medium`, `baseline_high` | **Baseline comparison** at 3 traffic loads: proposed vs Flat DQN, DQN without FL, FedAvg-cloud, **HierFAVG** (Liu et al., k1 = 5 / 10 / 20, k2 = 2), the **2 literature baselines** (`manogaran_ddqn_fl`, `suresh_fdrl`; `docs/BASELINES_FROM_PAPERS.md`), AODV-like, ETX shortest path, energy-aware ETX, min-hop, geographic, best-link, random | 9 + 7 |
| `ablation_medium`, `ablation_high` | **Ablation study**: remove one component at a time (CMI, critical events, TD-error replay, non-blocking learning, FL, adaptive FL -> periodic, SDN random CHs, clustering, beacon metadata, target network, hop feature) | 12 |
| `main` (+ `main_on_candidate`) | the 10-condition ablation + additive study (every_event / on_candidate training trigger) | 10 |
| `beacon` | what goes into the beacon (none / queue / energy / queue+energy / +delay / event-triggered) and **beacon interval** 0.25 / 0.5 / 0.75 / 1.0 s | 9 |
| `fl_update` | **FL update interval**: periodic every 2 / 5 / 10 / 20 episodes vs adaptive (default / strict / lax), weight-delivery rule, refresh interval, no FL | 11 |
| `scaling_N30`, `scaling_N120`, `scaling_N240` | **Network-size study**: 0.5x / 2x / 4x of the main 60-node network (N = 60 is `baseline_medium`, not repeated). Density, per-node load, simulated time and CH ratio are constant (section 4c). Same methods as the baseline study: proposed, Flat DQN, HierFAVG, the 2 literature baselines, ETX, energy-aware ETX, AODV-like | 5 + 3 each |
| `scaling` | no simulation: cross-N tables and figure (per-node energy and control bytes, PDR, delay) and paired tests of every method vs the proposed method **at the same N** | - |
| `cluster_cfg`, `ch_selection` | CH energy/CPU thresholds C1 60/50, C2 70/40, C3 80/30; hysteresis; threshold / capped / random / energy-only / link-aware CH choice | 9 + 9 |
| `threshold` | CMI threshold sweep, with and without critical-event preservation | 11 |
| `replay` | uniform vs TD-top-k vs PER replay, with and without SDN | 6 |
| `features` | **feature set**: local-only 5 inputs vs + hop distance H_i vs + link quality (RSSI) vs + both vs + path cost | 8 |
| `reward_weights`, `timing` | reward-weight sensitivity; async vs sync pipeline | 5, 3 |
| `literature_capacity` | sensitivity: the Manogaran / Suresh-style baselines with a 6-32-1 network (257 parameters) vs proposed vs HierFAVG | 4 |

(Runs per seed = conditions + non-learning baselines of that step; the table lists conditions.)

## 4a. Every experiment, one command each (the same studies `run_all_experiments.py` runs, one at a time)

```bash
python3 scripts/run_studies.py --study baseline_low        --seeds 4     # A  baseline comparison, low traffic    (16 runs per seed)
python3 scripts/run_studies.py --study baseline_medium     --seeds 4     # A  baseline comparison, medium traffic (16)
python3 scripts/run_studies.py --study baseline_high       --seeds 4     # A  baseline comparison, high traffic   (16)
python3 scripts/run_studies.py --study ablation_medium     --seeds 4     # B  ablation study, medium traffic      (12)
python3 scripts/run_studies.py --study ablation_high       --seeds 4     # B  ablation study, high traffic        (12)
python3 scripts/run_studies.py --study main                --seeds 4     #    10-condition ablation + additive study (10)
python3 scripts/run_studies.py --study main_on_candidate   --seeds 4     #    the same with the on_candidate training trigger (10)
python3 scripts/run_studies.py --study beacon              --seeds 4     # C  beacon content and interval         (9)
python3 scripts/run_studies.py --study fl_update           --seeds 4     # C' FL update interval, periodic vs adaptive (11)
python3 scripts/run_studies.py --study scaling             --seeds 4     # D  N = 30, 120, 240 (N = 60 is baseline_medium) + the cross-N report (27)
#   = scaling_N30, scaling_N120, scaling_N240 one by one, then:  python3 scripts/make_scaling_report.py
python3 scripts/run_studies.py --study cluster_cfg         --seeds 4     # E  C1 / C2 / C3 cluster thresholds     (9)
python3 scripts/run_studies.py --study ch_selection        --seeds 4     # E  cluster-head selection rules        (9)
python3 scripts/run_studies.py --study threshold           --seeds 4     # F  CMI threshold, with / without critical events (11)
python3 scripts/run_studies.py --study replay              --seeds 4     # F  replay selection                    (6)
python3 scripts/run_studies.py --study features            --seeds 4     # G  feature set                         (8)
python3 scripts/run_studies.py --study reward_weights      --seeds 4     # G  reward weights                      (5)
python3 scripts/run_studies.py --study timing              --seeds 4     #    async vs sync pipeline              (3)
python3 scripts/run_studies.py --study literature_capacity --seeds 4     #    sensitivity: literature baselines with a 6-32-1 network (4)
python3 scripts/collect_paper_data.py                                    # bundle: every table, figure and figure-data file -> paper_data_bundle/ + .zip
```

Add `--live --record_video` for the dashboard + video, `--workers 4` for parallel headless runs, `--force` to redo finished runs,
`--study a,b,c` to chain several, `--seeds 5` for a fifth seed. `--conditions c1,c2` runs only those conditions of a study (the others stay in the report).

## 4b. You already simulated everything except the 2 literature baselines (the situation after upgrading from the first v10 zip)

1. Unzip the new project over your existing project folder (same place as before). The zip contains **no results**, so your `results/` and `figures/` are untouched,
   and the code paths of the proposed method and of every baseline you already ran are bit-identical to the first v10 (checked: same PDR, energy and byte counts for the same seed).
   Do **not** run the clean-up of section 3.
2. Check the installation: `cd tests && python3 test_sanity.py && cd ..` (35 tests).
3. Simulate **only** the two new baselines (no existing run is repeated; 24 runs with 4 seeds, up to roughly 10 minutes on one core, a few minutes with `--workers 4` - estimates):

```bash
cd /mnt/f/Thesis_work/RA-HFRL
python3 scripts/run_literature_baselines.py --workers 4
```

   This runs `manogaran_ddqn_fl` and `suresh_fdrl` in `baseline_low`, `baseline_medium` and `baseline_high` for seeds 0-3, re-draws the tables and figures
   of those three studies with the new rows next to your existing ones, and rebuilds `paper_data_bundle/`.
4. Optional extras (each also only runs what is missing):

```bash
python3 scripts/run_literature_baselines.py --scalability --workers 4     # the redesigned network-size study N = 30 / 120 / 240, ALL methods (96 runs, see 4c)
python3 scripts/run_literature_baselines.py --capacity --workers 4        # sensitivity with a 6-32-1 network (16 runs)
python3 scripts/run_literature_baselines.py --studies baseline_medium     # only one load
python3 scripts/run_literature_baselines.py --quick                       # smoke test of the chain (6 episodes) -> results/study_*_quick/, never mixed with real results, never in the bundle
```

5. **The network-size study was redesigned** (section 4c), so it is not covered by step 3: run it once (it needs all methods, 96 runs with 4 seeds, up to about 10 minutes with `--workers 4`):
   `python3 scripts/run_studies.py --study scaling --workers 4`. Your old `results/study_scalability` (25 / 50 / 100 / 200) is no longer part of the project: it is ignored by the bundle and can be deleted or kept as a backup.
6. Equivalent, through the main runner: `python3 scripts/run_all_experiments.py --workers 4` also works, because it sees that `baseline_*` are now incomplete
   and runs only the missing (condition, seed) pairs; it will also run the new network-size study and `literature_capacity`. The dedicated script above is the more direct way.
7. Where to look: `figures/study_baseline_medium/fig_overview.png`, `results/study_baseline_medium/_report/table_mean_ci.md`, `tests_vs_reference.csv` (paired test of each method vs `proposed`),
   `pareto.csv`, and `paper_data_bundle/headline_all_studies.csv`.

`--quick` smoke tests are written to separate `results/study_<name>_quick/` folders (and `figures/study_<name>_quick/`): they are never mistaken for finished real runs and are left out of the bundle. Delete those folders whenever you like.

## 4c. Network-size study: why N = 30 / 60 / 120 / 240 and what is held constant

The main experiments use **60 nodes**, so the size study is built around that network: **0.5x, 1x, 2x and 4x** (N = 30, 60, 120, 240) and its N = 60 point **is** the main medium-load
experiment (`study_baseline_medium`; it is not simulated a second time, so the sweep cannot disagree with the main results). The earlier design (25 / 50 / 100 / 200) did not contain the
60-node network, used a different `steps_per_episode` rule below 60 nodes and drew only the proposed method; it was replaced. `python3 scripts/run_studies.py --study scaling` runs the three other sizes.

| quantity | rule | why |
|---|---|---|
| node density | area side = 400 m x sqrt(N / 60): 375 nodes / km2 at every N | the neighbourhood of a node (about the same number of neighbours) does not change; only the network grows |
| per-node traffic | same Poisson rate per node, traffic load `medium` | every node sees the same offered load |
| simulated time per episode | `steps_per_episode` = 200 x N / 60 (100, 200, 400, 800) | events per node, and therefore beacon / SDN / FL time per node, are the same; with a fixed 200 events a small network would simulate a longer episode |
| cluster heads | `max_chs` = N / 10 (3, 6, 12, 24) | the same 10 nodes per cluster as at N = 60 |
| everything else | episodes (40), seeds (0-3), one central gateway, radio and energy model, reward, features, FL thresholds (per cluster head), warm start, hyper-parameters of **every method** | each method has exactly its `baseline_medium` settings plus the four size parameters above (checked by test `t34`) |

Reading the results (`figures/study_scaling/fig_scaling.png`, `results/study_scaling/_report/`):
* Network-wide totals grow with N for any method, so the main figure uses **energy per node** and **control bytes per node** (PDR and delay are already intensive). Totals are in `fig_scaling_totals.png`.
* Methods are only compared **at the same N** (`tests_vs_proposed_by_N.csv`: paired over seeds, Holm-corrected within each N and metric; bottom row of `fig_scaling.png`).
* `settings_by_N.csv` lists what was really simulated at each N (read back from the saved configs): area, density, CH cap, events per episode, seeds.
* PDR falls as N grows for **every** method: the single central gateway serves all nodes at a constant per-node rate, so the load at the gateway's neighbourhood grows with N while its capacity does not.
  Say this in the thesis; it is a property of the scenario, not of the proposed method, and it is the reason methods are compared at the same N.
* Run time (estimates from this development machine): up to about 35 min on one core for all three sizes with 4 seeds, up to about 10 min with `--workers 4`; N = 240 takes about 50 s per learned run.

## 5. Where everything is saved

```
results/                                       RAW + TABLES  (every run, every number)
  study_<name>/
    <condition>/<run_id>/                      one folder per run
        config.json  summary.json              settings and ~185 final metrics (energy items, bytes, FL counts, critical events, loops ...)
        episode_metrics.csv                    every metric per episode (learning curves)
        training.csv  episode_reward.csv       loss / reward during training
        ch_workload.csv  per_node_stats.csv    per-CH and per-node load, energy, retention
        routing_events.csv  handover_events.csv  cluster_snapshot.csv  node_positions.csv  energy_timeline.csv
    _report/                                   TABLES of the study
        table_mean_ci.csv | .md | .tex         mean, std, 95 % CI of every metric, one row per condition
        per_seed_metrics.csv                   every number of every seed (long format)
        tests_vs_reference.csv                 paired t-test vs the reference, Holm-corrected p, mean difference + 95 % CI, Cohen dz
        pareto.csv                             PDR-constrained Pareto analysis (feasible = PDR >= 95 % of the best mean PDR)
        energy_breakdown.csv  comm_breakdown.csv   where the joules / bytes go
        all_runs_summary.csv                   the summary of every run, one row per run
figures/
  study_<name>/                                FIGURES of the study
    fig_overview.png                           PDR, delay, total energy (ALL costs), control bytes
    fig_pdr.png  fig_delay.png  fig_energy_total.png  fig_comm_bytes.png      one figure per objective
    fig_energy_breakdown.png  fig_comm_breakdown.png                           stacked bars per cost item
    fig_pareto.png                             control bytes vs energy, colour = delay, ring = PDR-feasible & non-dominated
    fig_curves_pdr.png  fig_curves_delay.png   learning curves, mean +/- 95 % CI over seeds
    fig_sweep.png                              (threshold, beacon, fl_update) objectives vs the swept parameter
    INDEX.md                                   which figure shows what and which CSV holds its numbers
    data/                                      THE NUMBERS BEHIND EVERY FIGURE (same file name stem, .csv)
    live_training.mp4, live_training_frames/, live_dashboard_data/      only with --live / --record_video
paper_data_bundle/  +  paper_data_bundle.zip   everything above copied into one tidy folder (made by the last step), plus
    MANIFEST.md and headline_all_studies.csv   (PDR / delay / total energy / control bytes of every condition of every study)
```

Re-draw the tables and figures of one study without re-simulating: `python3 scripts/make_guideline_results.py --phase study_baseline_medium`.
Rebuild the bundle: `python3 scripts/collect_paper_data.py`. Check fairness (which settings differ from the reference, same topology per seed):
`python3 scripts/verify_fairness.py --phase study_ablation_medium --reference proposed`.

## 6. How to read the results (what to look at for each guideline objective)

| objective | metric (column in `table_mean_ci`) | figure |
|---|---|---|
| less communication | `Control bytes: learning + beacon + SDN (kB)`, `FL bytes`, `FL aggregation rounds` | `fig_comm_bytes`, `fig_comm_breakdown` |
| less energy - **all costs** | `Total energy, ALL costs (J)` = radio (data, beacons, SDN/routing control, member->CH records, FL upload/broadcast/delivery) + modelled MCU compute (DQN inference, DQN training, CMI filter) | `fig_energy_total`, `fig_energy_breakdown` |
| lower end-to-end latency | `E2E delay (ms)`, `p95` | `fig_delay` |
| PDR kept high | `PDR` (mean of the last 10 episodes) | `fig_pdr`; `pareto.csv` marks PDR-feasible conditions |
| loops prevented | `Routing-loop events (must be 0)` | `table_mean_ci` |
| critical events preserved | `critical: link failure / route failure / congestion / neighbour loss`, `Records kept only because critical` | `table_mean_ci` of `threshold`, `ablation_*` |

## 7. Tuning (optional, never on the evaluation seeds)

```bash
python3 scripts/tune_proposed.py --grid fl --seeds 3          # adaptive-FL thresholds vs periodic FedAvg
python3 scripts/tune_proposed.py --grid learning --seeds 3    # lr / gamma / exploration
python3 scripts/tune_proposed.py --grid features --seeds 3    # hop distance vs link quality vs path cost
python3 scripts/tune_proposed.py --grid beacon --seeds 3      # beacon interval / metadata
```

Tuning refuses seeds below 100, so the evaluation seeds 0-3 are never used to choose settings. How the shipped defaults were chosen: `docs/TUNING_LOG.md`.

## 8. Troubleshooting

* `--live` opens no window in WSL: `MPLBACKEND=Agg python3 scripts/run_all_experiments.py --live` (frames and video are still saved).
* No video: install ffmpeg (`sudo apt install ffmpeg`). Frames stay in `figures/study_<name>/live_training_frames/`; stitch later with `python3 scripts/stitch_video.py <frames_dir> --fps 2 --out x.mp4`.
* Interrupted run: start the same command again; finished runs are skipped. A half-written run has no `summary.json` and is redone.
* Working on `/mnt/f` (Windows drive) is slower than the Linux home; for the full sweep copy the project to `~` and copy `paper_data_bundle.zip` back.
* After any code change run the tests again (`cd tests && python3 test_sanity.py`).

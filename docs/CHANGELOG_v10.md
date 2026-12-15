# v9 -> v10: what changed and why

Driven by the review guideline (reduce communication, save energy, reduce E2E latency, keep PDR high) and the four requested changes.

## The four requested changes

| # | request | what v10 does | where |
|---|---|---|---|
| 1 | Minimise neighbour metadata; reuse existing beacons | Feature set S_i = [Q_i, E_i, ETX_i, D_i, E_own, H_i]. Only Q_i and E_i are added to the existing routing beacon (+2 B); ETX_i, D_i, E_own are measured locally (0 B); H_i is already in the routing beacon header (0 B). Link quality (RSSI, local) and path cost are available as alternatives to H_i; the `features` and `beacon` studies compare them | `packet_env.py` (`BEACON_*`, `_cand_rows`), study `features`, `beacon` |
| 2 | Event-aware CMI | A routing event is kept if CMI >= threshold **or** it is critical: link failure / packet drop, route failure, congestion, neighbour loss (`critical_keep_prob = 1`). Counted per kind (`n_critical_*`, `pct_kept_by_critical`) and charged like any other record | `hierarchical_train.py`, studies `threshold`, `ablation_*` |
| 3 | Adaptive FL communication | `fl_mode="adaptive"` (default): a CH is ready after >= `fl_min_updates` training steps **and** a relative L2 model drift >= `fl_drift_thr`; the SDN aggregates when >= `fl_min_chs` CHs are ready (safety round after `fl_max_gap_episodes`); only participating CHs upload and receive the broadcast; CH -> member weight delivery only if drift >= `fl_deliver_drift_thr`. `fl_mode="periodic"` = classic fixed-interval FedAvg for comparison | `hierarchical_train.py`, study `fl_update` |
| 4 | Account for all energy costs | `total_energy_all_j` = data TX/RX + beacon TX/RX + routing/SDN control (reports, push, health/role, AODV discovery) + member -> CH records + FL upload / broadcast / CH -> member delivery (all deducted from the batteries) + modelled MCU compute for DQN inference, DQN training and the CMI filter. Reported item by item | `packet_env.py`, `hierarchical_train.py`, every table / figure |

## Other corrections requested

* **Legacy 5 -> 16 -> 4 model removed** from the code (class, helpers, tests, comparison arm, config). One shared 6 -> 16 -> 1 candidate DQN remains. The synthetic
  simulator, the NS-3 back-end and the old v9 scripts are gone as well (v9 NS-3 / Ryu files moved to `archive_v9_unused/`).
* **Reward and TD error.** Bellman target with a target network, computed on the *next hop's* candidate rows (terminal -> target = reward). A hop into a dead end is not
  credited as delivered.
* **Loop prevention.** Candidates must be strictly closer to the gateway (hop gradient) and not already on the packet's path; audit counter `pkt_loop_events` must be 0.
* **Beacon and FL update intervals tested** (`beacon` sweep 0.25 / 0.5 / 0.75 / 1.0 s and content variants; `fl_update` periodic 2 / 5 / 10 / 20 episodes vs adaptive variants).
* **Baselines.** Added HierFAVG (Liu et al., k1 = 5 / 10 / 20, k2 = 2), FedAvg-cloud, AODV-like (route-discovery cost charged), energy-aware ETX, min-hop, geographic, best-link, random; all
  start learning methods from the same warm-started model and pay the same beacons.
* **Ablation study** over every component (CMI, critical events, TD-error replay, non-blocking learning, FL, adaptive FL, SDN clustering, beacon metadata, target network, hop feature).
* **Statistics.** 4 evaluation seeds (0-3) everywhere; mean, std, 95 % CI; paired tests vs the reference with Holm correction; Cohen's dz; PDR-constrained Pareto analysis.
  Tuning uses disjoint seeds >= 100 and refuses seeds below 100.

## Outputs: everything saved and organised

Every run saves raw CSV/JSON; every study writes `_report/` tables (csv, md, tex, per-seed numbers, tests, Pareto, energy and communication breakdowns) and
`figures/study_<name>/` figures **with the numbers behind each figure in `data/`** and an `INDEX.md`. A final step copies everything into `paper_data_bundle/` (+ zip).
Layout and reading guide: `docs/SIMULATION_GUIDE.md`.

## Defaults of the proposed method (`run_hierarchical_training`)

threshold 0.02, critical events on, target network on (sync every 50 steps), lr 3e-4, gamma 0.95, epsilon 0.05 -> 0.01, warm start on, hop feature, beacons every 0.5 s with queue + energy
metadata, link-aware CH selection (cap 6, re-tier every 5 episodes), adaptive FL (300 steps, drift 0.20, deliver drift 0.10), async weight refresh every 300 events, 40 episodes x 200 events,
60 nodes, medium load. Full list: `config/default.yaml`.

## Files

New / rewritten: `scripts/run_studies.py`, `run_all_experiments.py`, `make_guideline_results.py`, `result_io.py`, `collect_paper_data.py`, `tune_proposed.py`, `verify_fairness.py`,
`tests/test_sanity.py` (35 tests), all docs. Removed: legacy model, synthetic and NS-3 back-ends, the v9 per-experiment scripts (`run_ablation_*`, `run_full_*`, `run_threshold_sweep`, ...), the notebook.


## Addendum: three literature baselines (Manogaran 2025, Suresh 2024, FedAda 2024)

* New parameters of `run_hierarchical_training` (all default to "off", so the proposed method and every earlier baseline are bit-identical - verified by running the previous code and the new code with the same seeds):
  `n_hidden`, `double_dqn`, `server_lr`, `fedada` (+ `fedada_pmin/pmax/u`), `cloud_trigger` (`all_chs` = HierFAVG, `pooled`). New helper `tiny_dqn.masked_double_q_batch`.
* New conditions `manogaran_ddqn_fl`, `suresh_fdrl`, `fedada` in `baseline_low/medium/high` and in the network-size study; new step `literature_capacity` (6-32-1 network sensitivity).
* New: `scripts/run_literature_baselines.py` (simulates only the new baselines and merges them with existing results), `run_studies.py --conditions`, `docs/BASELINES_FROM_PAPERS.md`.
* Fix: `--quick` smoke tests now write to `results/study_<name>_quick/` (they used to share the folder of the real study, so a later real run could be skipped as "already done"); the bundle ignores `*_quick`.
* Fix: stale comment in `hierarchical_train.py` that said radio energy is not deducted from the batteries (it is, through `env.charge_energy`).
* Tests: 35 (new: double-DQN target, damped server step, registry/validation, mechanism + aggregation check of the three baselines at the production horizon).

## Addendum 2: network-size study redesigned (consistent with the 60-node main experiment)

* Problem: the old `scalability` step (25 / 50 / 100 / 200) did not contain the 60-node main network, used `steps_per_episode = 200` below 60 nodes (a longer simulated episode for small networks) and `max(100, ...)` above,
  gave Flat DQN a different learning rate than in the baseline study, pooled all N into one Pareto set / overview, tested every condition against `proposed_N50` regardless of its own N, drew only the proposed method, and plotted network-wide totals.
* Now: N = 30 / 60 / 120 / 240 (0.5x, 1x, 2x, 4x), N = 60 = `baseline_medium`; steps per episode, area and CH cap scale with N (constant density, per-node load, simulated time, CH ratio); every method has exactly its
  `baseline_medium` settings plus the four size parameters. New studies `scaling_N30|N120|N240`, new `scripts/make_scaling_report.py` (per-node metrics, paired tests at the same N, `settings_by_N.csv`, `fig_scaling*.png`).
  The old `study_scalability` is ignored by the bundle. Tests `t34`, `t35` (35 in total).

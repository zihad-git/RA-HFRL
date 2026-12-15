# Metrics and claims - how to report your results

Positioning: **resource-aware, communication-efficient learning for reliable and low-latency routing.** The result to demonstrate is *lower total communication and energy,
lower (or equal) latency, and PDR maintained at or above the reliability target* - not "DQN beats everything". Do not optimise communication at the expense of PDR.

## Metrics (columns of every `table_mean_ci`)

| metric | definition |
|---|---|
| PDR | delivered / (delivered + dropped) packets, mean of the last 10 episodes |
| E2E delay (ms), p95 | source -> gateway delay of delivered packets, last 10 episodes |
| Total energy, ALL costs (J) | radio energy of data, beacons, SDN/routing control, member -> CH records, FL upload / broadcast / CH -> member weights + modelled MCU compute of DQN inference, DQN training, CMI filter |
| Energy / delivered packet (mJ) | total energy / delivered packets |
| Control bytes (kB) | beacons + SDN control + learning traffic (member -> CH records + model upload + model downlink) |
| FL bytes, FL rounds | learning traffic only; number of aggregation rounds |
| Records retained by CMI / kept only because critical | stage-1 retention; share of events kept only by the critical-event rule |
| critical: link failure / route failure / congestion / neighbour loss | counts of the four critical-event kinds |
| Routing-loop events | audit counter, must be 0 |

All studies use the same definitions; 4 seeds; the reference condition of each study is the red bar. `tests_vs_reference.csv` gives the paired difference with a 95 % CI and the Holm-corrected p-value.

## What you may claim, depending on what your run shows

Look at `study_baseline_medium` and `study_baseline_high` first (`fig_overview.png`, `pareto.csv`), then `study_ablation_*`.

1. **Cost of intelligence** (expected to hold, check it): the proposed method uses fewer control bytes and less total energy than Flat DQN, FedAvg-cloud and HierFAVG at comparable PDR / latency. State the percentages from `table_mean_ci` and the CI from `tests_vs_reference.csv`.
2. **Adaptive FL**: `fl_update` shows fewer aggregation rounds and FL bytes than periodic FedAvg at equal PDR. Report the `adaptive_*` vs `periodic_*` rows.
3. **Event-aware CMI**: `threshold` shows what the critical-event rule keeps (`Records kept only because critical`) and what it costs; `ablation_*` shows `wo_critical_events`.
4. **Minimal metadata**: `beacon` (what each field and interval costs) and `features` (hop vs link quality vs path cost).
5. **Against non-learning routers (ETX, energy-aware ETX, AODV-like)**: in the tuning runs ETX / energy-aware ETX had higher PDR, equal or lower delay and lower energy than the proposed method, because
   they communicate almost nothing. **If your evaluation shows the same, say so** and frame the claim as "the learned router approaches the delivery of the classical routers while
   costing less than other learned / federated approaches", and discuss where learning could pay off (changing topology, heterogeneous traffic) - do not claim to beat ETX unless `tests_vs_reference.csv`
   shows it with a significant paired difference. AODV-like is charged for route discovery, so it is expected to be the most expensive in control energy.
6. **PDR target**: `pareto.csv` marks which conditions keep PDR >= 95 % of the best mean PDR and which of those are non-dominated in (control bytes, energy, delay). A method outside the feasible set should
   not be presented as an improvement, even if it communicates less.

## Against the three literature baselines (`manogaran_ddqn_fl`, `suresh_fdrl`, `fedada`)

Read them in `study_baseline_low|medium|high` (`tests_vs_reference.csv`, `pareto.csv`) exactly like HierFAVG: they share the proposed method's model, reward, features and energy accounting, and differ only by the mechanism
each paper describes. Claim what the paired tests show, per load: fewer control bytes / less total energy **at PDR and delay that are not significantly worse**. If one of them is statistically indistinguishable from the proposed
method on a metric, say so for that metric. `literature_capacity` shows what changes when these baselines use a 2x larger network. Check how far the FedAda-style baseline actually moves its schedule (`kappa1_mean`, `kappa1_final` in each `summary.json`): in a one-seed check it moved only between 8 and 10, so it may behave much like
HierFAVG; do not describe it as the full FedAda algorithm.

## Network-size study (`figures/study_scaling/`, `results/study_scaling/_report/`)

The sweep is N = 30 / 60 / 120 / 240, i.e. 0.5x-4x of the main 60-node network; N = 60 **is** `study_baseline_medium`. Only N, the area (constant density, 375 nodes / km2), the cluster-head cap (N / 10) and the
events per episode (200 x N / 60, constant simulated time) change; every method keeps its `baseline_medium` settings (`docs/SIMULATION_GUIDE.md`, section 4c; `settings_by_N.csv` proves what was simulated).
* Quote **per-node** energy and control bytes (network totals grow with N for any method) and compare methods **only at the same N** (`tests_vs_proposed_by_N.csv`, paired, Holm-corrected).
* A scaling claim is "the proposed method's per-node control bytes / energy grow more slowly (or stay lower) than X's as N grows, at a PDR that is not significantly worse at each N" - read it from the bottom row of `fig_scaling.png`.
* PDR decreases with N for every method because one central gateway serves all nodes at a constant per-node rate; state this and do not present the PDR level at N = 240 as a result of the method.
* Not claimed: behaviour with several gateways, mobility, or networks larger than 240 nodes; the CH ratio (1 per 10 nodes) and the FL thresholds were not re-tuned per N.

## Do not claim

* Real-hardware energy: MCU compute energy is a model (1 nJ per MAC); ACK frames are not charged. Say "modelled energy".
* Network lifetime: no node depletes in the default runs; the energy results compare consumption.
* Anything on the evaluation seeds that was tuned on them: the defaults were chosen on seeds >= 100 (`docs/TUNING_LOG.md`).
* That AODV-like, HierFAVG, Manogaran-, Suresh- or FedAda-style baselines are the original implementations or reproduce the papers' published numbers: they are re-implementations of the described mechanisms inside this simulator (`docs/BASELINES_FROM_PAPERS.md`: what was assumed, what was left out). Write "X-style" or "our re-implementation of X".
* Significance without the paired test: with 4 seeds, use `tests_vs_reference.csv` (Holm-corrected) and quote the CI, not only the mean.

## Checks to quote as correctness evidence

`cd tests && python3 test_sanity.py` (35 tests: model size 129, masking, Bellman target, fixed normalisation, beacon bytes and energy, critical events survive a threshold that discards everything,
loop-free forwarding, reward not credited on dead ends, determinism, energy adds up, adaptive FL sends less than periodic, baselines incl. the three literature baselines, registry, exporter) and `pkt_loop_events = 0` in every run.

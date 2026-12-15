# The three literature baselines - what is implemented, what is assumed, how to describe it in the paper

These are **re-implementations inside this simulator** of the mechanisms that three recent papers describe. The authors' code was not used
and only the published algorithm descriptions were available (abstract / method-section level, several hyper-parameters unspecified).
Everything the papers do not state is set to the **same value as the HierFAVG baseline** (`docs/METRICS_AND_CLAIMS.md`), so that the only differences
between a literature baseline and HierFAVG are the mechanisms the paper itself describes.

| condition name | paper | what it adds to HierFAVG (client-edge-cloud FL, k1 = 10 local updates per edge round, k2 = 2 edge rounds per cloud round) |
|---|---|---|
| `manogaran_ddqn_fl` | Manogaran et al., *Sensors* 2025, 25, 3084 - adaptive routing with double deep Q-learning + federated learning | **Double DQN** target (online network picks the best next-hop candidate, target network evaluates it); cluster heads = the nodes with the **highest residual energy** (`ch_selection=energy_only_capped`); models aggregated by the cluster heads, then synchronised globally |
| `suresh_fdrl` | Suresh et al., *Measurement: Sensors* 2024 - federated deep RL routing for WSN | cluster heads = highest residual energy; the aggregating node updates the global parameters with a **damped step** `theta <- theta + beta * (mean_i theta_i - theta)`, beta = 0.5, at the edge and at the cloud level; plain DQN target |
| `fedada` | *FedAda*, IEEE Trans. Services Computing 17(6), 2024 - adaptive aggregation frequencies for hierarchical FL | HierFAVG whose **(p, q) = (k1, k2) are re-derived during training** from measured gradient statistics instead of being fixed |

Identical for every learned method (so the comparison isolates the learning / aggregation mechanism): the packet-level simulator, topology and seeds,
the 6-16-1 candidate DQN (129 parameters, warm start), the state features, the reward, the replay and exploration settings, the radio and the energy
accounting (radio + modelled compute, every message charged).

## What each implementation does, exactly

**Manogaran-style** (`double_dqn=True`, `ch_selection="energy_only_capped"`, `cloud_trigger="pooled"`)
* Bellman target `r + gamma * Q_target(s', argmax_a Q_online(s', a))` over the valid next-hop candidates, in the per-event preparation and in the batch update (`tiny_dqn.masked_double_q_batch`; the extra online pass is charged as compute).
* Cluster heads: the `max_chs` (= 6) alive nodes with the most residual energy (SDN controller mode `energy_only_capped`); members attach to their best head.
* Because energy-based heads rotate, "every head has k2 edge rounds" almost never holds, which would leave the global model unsynchronised. `cloud_trigger="pooled"` fires the cloud round when the edge rounds pooled over the current heads reach `k2 x (number of heads)`. HierFAVG itself keeps the original rule (`all_chs`), so its results are unchanged.

**Suresh-style** (`server_lr=0.5`, `ch_selection="energy_only_capped"`, `cloud_trigger="pooled"`)
* Same clustering and pooled cloud trigger as above. `_server_step(prev, new, beta)` blends the aggregate into the previous model: `beta = 1` is plain FedAvg, `beta = 0.5` is the damped update.

**FedAda-style** (`fedada=True`)
* Every gradient step records the squared gradient norm (sigma^2 estimate) and the local smoothness `L = ||g_t - g_(t-1)|| / ||w_t - w_(t-1)||`. After every edge aggregation the exponentially smoothed product `sigma^2 * L` is compared with its first value:
  `p = clip(round(k1_0 * sqrt(ref / current)), 2, 40)`, `q = clip(round(0.2 * p), 1, p - 1)` (so q < p). A falling gradient energy lengthens the local phase (fewer aggregations later in training), a rising one shortens it.
* The chosen schedule is stored in `summary.json` (`kappa1_final`, `kappa2_final`, `kappa1_mean`) and in `fedavg_rounds.csv`.

## What is NOT the paper (write this in the thesis)

* **Assumed values** (not given in the parts of the papers that were read): network size (6-16-1, same as ours), aggregation frequency (k1 = 10, k2 = 2), beta = 0.5, the FedAda bounds `p in [2, 40]`, `q = 0.2 p`, the smoothing factor 0.3.
* **Clustering**: the papers use K-means clusters with the highest-energy node as head; here the simulator's SDN controller supplies clusters (highest-energy heads, capped at 6). It is the same cluster mechanism for all methods, only the head-selection rule differs.
* **Reward**: every method uses the simulator's reward (PDR / delay / energy / queue terms). The papers' own reward weights were not used, again to isolate the learning and aggregation mechanisms.
* **FedAda**: the paper derives the frequencies from a convergence bound and adds rules for heterogeneous clients; this baseline keeps the idea (re-deriving p and q from measured L and sigma^2) with the simple rule above and **without** the heterogeneity rules. Call it *FedAda-style adaptive aggregation*.
* The papers were evaluated in other simulators with other networks, so numbers are **not comparable with their published tables**; the comparison is within this simulator only.

Suggested wording: "We re-implemented the learning and aggregation mechanisms of [Manogaran 2025], [Suresh 2024] and [FedAda 2024] in our packet-level simulator. Parameters the papers do not specify were set to the values of the HierFAVG baseline; the baselines use the same reward, features, model size and energy accounting as the proposed method."

## Sensitivity: larger networks

The two routing papers use deeper networks than our 129-parameter model. Because a larger model also means larger FL messages, using it as the main baseline would inflate our communication advantage, so the main conditions use the same 6-16-1 model. The step `literature_capacity` repeats `manogaran_ddqn_fl` and `suresh_fdrl` with a 6-32-1 network (257 parameters) next to `proposed` and `hierfavg`; report it as a sensitivity result.

## Commands

```bash
python3 scripts/run_literature_baselines.py                    # ONLY the 3 baselines, in baseline_low / medium / high (36 runs with 4 seeds)
python3 scripts/run_literature_baselines.py --workers 4        # the same, 4 processes
python3 scripts/run_literature_baselines.py --scalability      # + the network-size study N = 30 / 120 / 240 with ALL methods incl. these 3 (108 runs; N = 60 is baseline_medium)
python3 scripts/run_literature_baselines.py --capacity         # + the 6-32-1 sensitivity study (16 runs)
python3 scripts/run_studies.py --study baseline_medium --conditions fedada,suresh_fdrl     # any subset of conditions of any study
```

Runs that already exist are never repeated; the tables, figures and the paper-data bundle of every touched study are rebuilt with the new rows included.

## References (author lists and exact titles: take them from the publisher pages when you write the bibliography)

* Manogaran et al. (2025), *Sensors* 25, article 3084: adaptive routing with double deep Q-learning and federated learning.
* Suresh et al. (2024), *Measurement: Sensors*: federated deep reinforcement learning routing for wireless sensor networks.
* FedAda (2024), *IEEE Transactions on Services Computing* 17(6): adaptive aggregation frequencies for hierarchical federated learning.
* Liu et al. (2020), "Client-Edge-Cloud Hierarchical Federated Learning", IEEE ICC (HierFAVG, the fixed-frequency reference).

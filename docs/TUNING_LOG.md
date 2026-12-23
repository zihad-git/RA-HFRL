# Tuning log (tuning seeds 100-102 only - never the evaluation seeds 0-3)

Setup: packet-level simulator, 60 nodes, medium load unless stated, 40 episodes x 200 events, 3 seeds (100, 101, 102), means over seeds.
These numbers choose the defaults; they are **not** results. Your own runs on seeds 0-3 are the results.
Reproduce with `python3 scripts/tune_proposed.py --grid <fl|learning|threshold|features|beacon> --seeds 3` (3 seeds, never < 100).

## 1. Adaptive-FL thresholds (lr = 1e-3 at the time)

| FL setting | PDR | delay (ms) | total energy (J) | control bytes (kB) | FL rounds |
|---|---|---|---|---|---|
| periodic, every 2 episodes | 0.498 | 27.9 | 30.0 | 243 | 20 |
| adaptive (100 steps, drift 0.03, deliver 0.02) | 0.507 | 27.1 | 28.2 | 168 | 17.7 |
| adaptive (300, 0.10, 0.05) | 0.511 | 25.4 | 27.5 | 129 | 7 |
| **adaptive (300, 0.20, 0.10)  <- shipped** | 0.508 | 26.4 | 27.3 | 120 | 6.3 |
| adaptive (600, 0.30, 0.10) | 0.510 | 24.7 | 27.1 | 117 | 2 |
| adaptive (600, 0.30, 0.20) | 0.513 | 22.7 | 26.9 | 110 | 2 |

Reading: adaptive aggregation roughly halves the communication of periodic FedAvg with equal or slightly better PDR. The differences in PDR / delay between the adaptive settings are
within seed noise (3 seeds). (300, 0.20, 0.10) was chosen as a middle setting that still aggregates about 6 times per run; the two stricter settings aggregate only twice, which is barely federated learning.
The `fl_update` study re-tests all of them on the evaluation seeds.

## 2. Learning rate and other learning settings

Diagnostic: a **warm-start-only** model (no learning at all) gave PDR 0.516 / 21.9 ms, i.e. as good as or better than the model trained with lr = 1e-3 (0.508 / 26.4 ms). The hop-cost warm start is already a strong
router in this simulator and the learned part adds little over it. A smaller learning rate stops the training from degrading it:

| lr | PDR | delay (ms) | energy (J) | control (kB) |
|---|---|---|---|---|
| 1e-3 | 0.508 | 26.4 | 27.3 | 120 |
| **3e-4  <- shipped for the proposed method** | 0.521 | 21.0 | 26.9 | 110 |

For the learned baselines the better of {1e-3, 3e-4} was used (Flat DQN is worse at 3e-4 -> 1e-3; FedAvg-cloud and HierFAVG showed no consistent gain -> 1e-3), so no baseline is handicapped.
Not better than the defaults: gamma 0.8 / 0.5, batch 32, target sync every 200 steps, CMI threshold 0.01.

## 3. Comparison on the tuning seeds (lr = 1e-3 for all learning methods; before the lr change above)

| method | medium: PDR / delay ms / energy J / control kB | high: PDR / delay ms / energy J |
|---|---|---|
| RA-HFRL (proposed) | 0.508 / 26.4 / 27.3 / 120 | 0.495 / 75.9 / 26.3 |
| Flat DQN | 0.522 / 20.8 / 32.6 / 213 | 0.519 / 54.2 / 32.4 |
| FedAvg-cloud | 0.519 / 22.1 / 29.1 / 175 | 0.521 / 56.6 / 28.9 |
| HierFAVG (k1 = 10) | 0.514 / 21.8 / 29.6 / 383 | 0.523 / 53.4 / 29.2 |
| ETX shortest path | 0.561 / 19.4 / 23.4 / 16 | 0.548 / 62.4 / 21.9 |
| energy-aware ETX | 0.561 / 17.9 / 24.6 / 16 | 0.557 / 45.3 / 23.9 |

## 4. What this means for the thesis (read before writing the results chapter)

* Against the **learning / federated baselines** the proposed method communicates far less (about -45 % control bytes vs Flat DQN, -30 % vs FedAvg-cloud, -70 % vs HierFAVG) and spends about 6-16 % less total energy
  in these tuning runs; with lr = 3e-4 its PDR and delay are within about 0.01 / 1-2 ms of them. Whether this holds on the evaluation seeds is decided by your run.
* Against the **non-learning routers** (ETX, energy-aware ETX) the proposed method did **not** win on PDR, delay or energy in these tuning runs: ETX is a strong baseline in this simulator and communicates almost nothing.
  This must be reported as measured. The defensible claim is the cost-of-intelligence one (see `docs/METRICS_AND_CLAIMS.md`), not "better than ETX".
* The `features` study (hop vs RSSI vs path cost) is expected to matter: on tuning seeds the path-cost feature (path ETX to the sink, also carried by the existing routing beacon) was slightly more informative than hop count.
  Hop is the shipped default because it is the preferred feature set of the review; report the comparison.

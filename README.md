# RA-HFRL: Resource-Aware Hierarchical Federated Reinforcement Learning for Energy-Efficient Routing in WSNs

This repository contains the simulation code for the paper *"Resource-Aware Hierarchical Federated Reinforcement Learning for Energy-Efficient Routing in WSNs"*.

RA-HFRL is a routing method for wireless sensor networks (WSNs). A small Deep Q-Network (DQN) helps each node choose the next hop for a packet. The main goal is to reduce the communication and energy that learning needs, while keeping packet delivery and delay close to those of other federated routing methods.

## Project information

- **Authors:** Md Yasin Zihad, Bhobotosh Tanchangya, and Md Obaidur Rahman (corresponding author)
- **Affiliation:** Department of Computer Science and Engineering, Dhaka University of Engineering & Technology (DUET), Gazipur, Bangladesh
- **Background:** The work was done as a BSc thesis project under the supervision of Dr. Md. Obaidur Rahman, Professor, Department of CSE, DUET Gazipur.
- **License:** PolyForm Noncommercial License 1.0.0. See the `LICENSE` file. The software may be used for noncommercial purposes under the license terms. Commercial use is not permitted.

## Main idea

RA-HFRL combines three ideas, which are also the three contributions of the paper:

1. **Resource-aware architecture:** An SDN controller selects cluster heads (CHs). The CHs train a lightweight routing model, and the other nodes (members) forward packets with a separate copy of the model.
2. **Selective experience reporting:** A member sends an experience to its CH only when its Composite Metadata Importance (CMI) score reaches a threshold, or when a critical event occurs.
3. **Adaptive model exchange:** The controller combines CH models only when the CHs are ready (enough training and enough model drift), or when a timeout is reached. A separate drift threshold controls when a CH sends new weights to its members.

## Main results in the paper

These results come from simulations with 60 static nodes, three traffic loads, and four paired seeds (0 to 3). RA-HFRL is compared with two baselines, DDQN-FL and Suresh_FDRL.

- RA-HFRL reduced accounted control bytes by 67.4–71.9% and modelled sensor energy by 15.8–17.8%. Both reductions were significant after Holm correction.
- The saving comes mainly from adaptive model sharing, which sends far fewer model uploads and broadcasts than the baselines.
- The differences in packet delivery ratio (PDR) and end-to-end delay were not significant. Under high load, RA-HFRL had a lower mean PDR and a higher mean delay than both baselines.
- Differences that are not significant do not show that the methods are equal.

These are simulation results. They are not proof of performance in a real network.

## Useful documentation

- `docs/SIMULATION_GUIDE.md` explains how to run the simulations.
- `docs/METRICS_AND_CLAIMS.md` explains what the results do and do not show.
- `docs/TUNING_LOG.md` explains how the default settings were selected.
- `docs/BASELINES_FROM_PAPERS.md` explains how the two baselines were adapted from their papers.

## Installation and running the experiments

Run these commands from the project folder:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cd tests
python3 test_sanity.py
cd ..

rm -rf results figures paper_data_bundle paper_data_bundle.zip
mkdir figures

python3 scripts/run_all_experiments.py --live
```

The test command runs the project's 35 sanity tests. The experiment command runs all studies of this repository with four evaluation seeds. It creates tables, figures, and figure data.

If the other experiments have already been completed and you only need to run the two baselines from the paper, use:

```bash
python3 scripts/run_literature_baselines.py --workers 4
```

## 1. How the method works

### Network model

The default settings follow Table I of the paper.

| Setting | Value |
|---|---|
| Sensor nodes | 60, static |
| Deployment area | 400 × 400 m, gateway at (200, 200) m |
| Traffic per node | 4, 10, and 20 packets/s (low, medium, high load) |
| Packet size | 128 bytes (1024 bits) |
| Run length | 40 episodes of 200 routing events each |
| Routing event | One node choosing the next hop for one packet |
| Evaluation seeds | 0, 1, 2, 3 (paired) |
| Radio | Transmit power 12 dBm, path loss 40 dB at 1 m, path-loss exponent 3, shadowing 3 dB, minimum RSSI −92 dBm |
| Packet reception ratio | 1 / (1 + exp(−(RSSI + 88) / 2)) |
| Link and queue limits | 4 attempts per hop, queue of 20 packets, hop limit of 10 |
| Battery | 3 J capacity; the initial charge is random between 50% and 100% |
| Radio energy | Electronics 50 nJ/bit, amplifier 100 pJ/bit/m² |
| Computing energy | 1 nJ per multiply-accumulate operation (assumed, not measured) |
| Beacon | 16 bytes every 0.5 s |

The SDN controller runs as software at the gateway, so no controller–gateway link is simulated. The wireless messages between the nodes and the gateway are simulated, and their cost is charged to the nodes.

### Workflow

RA-HFRL has three tiers: sensor nodes route packets and filter experiences, CHs train the model, and the SDN controller selects the CHs and combines their models. The workflow has four phases:

| Phase | When | What happens |
|---|---|---|
| A | Every 5 episodes | The controller selects the CHs, and the nodes join them. |
| B | Every routing event | A node chooses the next hop with the forwarding model and applies the CMI filter to its experience. |
| C | Every routing event | The CH stores the experiences it receives, trains the learning model, and updates the forwarding model when needed. |
| D | End of every episode | The controller checks whether the CH models should be combined. |

### Three model copies in each cluster

Each cluster keeps three copies of the routing network:

- **Learning model θ<sub>L</sub>:** trained by the CH.
- **Target model θ<sup>−</sup>:** used only to compute training targets. It is synchronized with θ<sub>L</sub> every 50 training steps.
- **Forwarding model θ<sub>F</sub>:** used by all members to choose next hops.

Members keep using θ<sub>F</sub> while the CH updates θ<sub>L</sub>, so training never delays packet forwarding.

### Small DQN model

RA-HFRL uses one small neural network to score each possible next-hop neighbour. The network has the structure **6 -> 16 -> 1** (16 hidden ReLU neurons) and contains **129 parameters**. At 32-bit precision, the model is 516 bytes.

For each candidate neighbour, the network receives six input values. The node chooses the valid candidate with the highest score, and it explores randomly with a probability that falls from 0.05 to 0.01 over the 40 episodes. Invalid candidates are ignored. The same network weights score every candidate, so the model size does not depend on the number of neighbours.

A candidate must be closer to the gateway than the node (by hop count) and alive. At most six candidates are kept, ranked by path cost. A node on the packet's path is never selected.

All input values are scaled to the range 0 to 1 using fixed physical ranges. The inputs are listed in the same order as in the paper.

| Input | Meaning | Source | Scaling |
|---|---|---|---|
| `q_i` | Neighbour's queue length | Routing beacon | Divided by 20 |
| `e_i` | Neighbour's remaining energy | Routing beacon | Divided by its capacity |
| `ETX_i` | Expected number of transmissions on the link | Local ACK statistics | (min(ETX, 6) − 1) / 5 |
| `d_i` | Time to send a packet and receive its ACK | Local measurement | min(1, delay / 60 ms) |
| `e_u` | This node's remaining energy | Local measurement | Fraction of capacity |
| `h_i` | Neighbour's hop distance from the gateway | Routing beacon header | min(1, hops / 10) |

Signal strength (RSSI) is not an input. All learning methods start from the same warm-start model, which is fitted to a simple hop-cost rule on random inputs. No simulation data are used for this fit.

### Reward

After each hop, the node receives a reward that combines four terms: delivery (weight 0.30), normalized delay (0.45), normalized energy (0.10), and congestion, meaning the next-hop queue is more than 80% full (0.15). All compared methods use the same reward.

### Neighbour information in routing beacons

The method reuses the existing routing beacon. Each beacon has 16 bytes: a 10-byte header, a 4-byte payload that the routing already sends (hop or path cost and parent), and **2 added bytes** with the sender's queue level and remaining energy. The values from beacons can be slightly outdated.

### Cluster head selection

Every 5 episodes, each node sends a 16-byte report with its residual energy, processing load, and memory load. The controller replies with an 8-byte role message. The processing and memory loads are simulated values, not measurements.

A node is eligible to be a CH if its residual energy is above 70% and its processing load is below 40%. If fewer than six nodes are eligible, the controller adds the healthiest remaining nodes. It then selects at most six CHs, one at a time. Each time, it takes the candidate with the highest score:

```text
S = 0.35 * energy + 0.15 * (1 - load) + 0.25 * connectivity + 0.25 * spacing
```

Connectivity is high when a node has close neighbours. Spacing is high when a node is far from the CHs that are already selected. This spreads the CHs over the area. A member joins the CH with the strongest simulated RSSI, and it stays there until the next selection.

### Event-aware CMI filtering

After each forwarding decision, a node computes the CMI score. This is the mean absolute change of the six candidate features between two consecutive decisions of the same node.

A node sends the experience to its CH only if the CMI score is at least **τ = 0.02**, or if the event is critical. All other experiences are discarded.

An event is critical when:

- the hop fails (all attempts fail);
- the next hop has no onward route;
- the chosen neighbour's queue is more than 80% full; or
- the node has fewer valid neighbours than at its previous decision.

An experience record takes 20 + 12|C′| bytes in 16-bit fixed point, where |C′| is the number of valid candidates at the next hop. A CH keeps its own experiences in its buffer, so they use no radio energy, but they still count as control bytes.

### Learning at the cluster head

- The CH stores up to 2,000 experiences in a replay buffer.
- For each experience, the CH computes the temporal-difference (TD) error once, when the experience arrives. The training target is `r + γ · max f(θ⁻)(next candidates)`, with γ = 0.95. If the packet reached the gateway or no valid candidate remains, the target is the reward. A packet sent into a dead end is not counted as delivered.
- When the buffer holds at least 16 experiences, the CH keeps the half with the highest TD errors and draws a minibatch of 16 at random from that half.
- The CH trains once per routing event generated by any cluster member. It uses the Adam optimizer with a learning rate of 3 × 10⁻⁴.
- In the paper's ablation, TD-error selection showed no significant benefit in PDR, energy, or control overhead.

### Updating the forwarding model

Every 300 cluster routing events, the CH computes the relative model drift:

```text
Δ(θ, θ_ref) = ||θ − θ_ref||₂ / ||θ_ref||₂
```

Only if Δ(θ<sub>L</sub>, θ<sub>F</sub>) ≥ 0.10 does the CH send θ<sub>L</sub> to its members. The members then replace θ<sub>F</sub>. Otherwise nothing is sent. The first model is always sent.

### Adaptive federated aggregation

1. Members send selected experiences to their CH.
2. CHs train their learning models θ<sub>k</sub>.
3. At the end of each episode, the controller checks which CHs are ready. A CH is ready when it has done at least 300 training steps since its last upload and Δ(θ<sub>k</sub>, θ<sub>g</sub>) ≥ 0.20.
4. A regular round takes place when at least min(2, A) CHs are ready (A is the number of currently selected CHs) and at least 2 episodes have passed since the last round. If 15 episodes pass without a round, the controller forces one.
5. The controller combines the uploaded models with FedAvg, weighted by replay-buffer size n<sub>k</sub>: θ<sub>g</sub> = Σ (n<sub>k</sub> / Σ n<sub>m</sub>) θ<sub>k</sub>.
6. The controller sends θ<sub>g</sub> back to the participating CHs. They use it as their new learning model and target model.
7. A CH passes θ<sub>g</sub> to its members only if Δ(θ<sub>g</sub>, θ<sub>F</sub>) ≥ 0.10.

Each round costs one 516-byte upload per participating CH and one 516-byte global broadcast. Selecting the CHs costs 24 bytes per node per selection round. The simulation does not charge any bytes for the readiness check.

The setting `fl_mode="periodic"` can be used to restore fixed-interval FedAvg for comparison.

### Routing loops

The simulator counts routing-loop events using `pkt_loop_events`. This count must be zero in every run, and the tests check this condition.

### Counting energy use

Total energy is the sum of the energy for data forwarding, beacons, learning communication, controller messages, and computation. The simulator counts energy used for:

- Sending and receiving data packets.
- Sending and receiving routing beacons.
- SDN reports, health messages, and cluster-role messages.
- AODV route discovery (for the AODV-like method only).
- Sending experience records from members to CHs.
- Uploading and broadcasting federated-learning models.
- Sending updated model weights from CHs to members.
- DQN prediction and training.
- Preparing TD-error values.
- CMI filtering.

The simulator estimates computing energy using an assumption of 1 nJ per multiply-accumulate operation. This value is modelled. It was not measured on real hardware.

The non-learning baseline methods are also charged for their beacon, route-discovery, and basic decision-computing costs. This helps make the comparisons fair.

### Metrics

- **PDR** is the number of delivered packets divided by the number of delivered plus dropped packets.
- **Delay** is the mean end-to-end delay of delivered packets.
- PDR and delay are measured over the **last 10 episodes**. Energy and control bytes are totals over **all 40 episodes**, because the cost of learning is spent during training.
- **Control bytes** are the bytes of beacons, experience records, model uploads, global broadcasts, member updates, and CH selection.
- **Saving** is (X<sub>base</sub> − X<sub>RA-HFRL</sub>) / X<sub>base</sub> × 100%, where X is total energy or control bytes.

## 2. Baselines, ablation studies, and statistics

### Baselines in the paper

The paper compares RA-HFRL with two baselines:

| Name in the paper | Name in the code | Based on |
|---|---|---|
| DDQN-FL | `manogaran_ddqn_fl` | Manogaran et al. |
| Suresh_FDRL | `suresh_fdrl` | Suresh et al. |

Both baselines are re-implemented from the published descriptions. They are not the original authors' source code. All methods use the same 6–16–1 network, features, reward function, radio and energy models, and beacon settings. Both baselines share the same aggregation frequency and other settings. Where a paper does not specify a setting, the project uses the corresponding HierFAVG setting. More details are in `docs/BASELINES_FROM_PAPERS.md`.

### Other methods in this repository

The repository also contains methods and studies that are **not** part of the paper's main comparison. They were used for development and tuning:

- Methods without learning: AODV-like routing, ETX shortest path, energy-aware ETX, minimum-hop routing, geographic greedy routing, best-link greedy routing, and random routing.
- Learning methods: Flat DQN, DQN without federated learning (CH local learning), FedAvg-cloud, and HierFAVG.
- Further studies of beacon settings, input features, cluster-head selection, replay method, reward weights, network size (30, 60, 120, and 240 nodes), and synchronous versus asynchronous learning.

### Studies in the paper

- **Main comparison:** RA-HFRL, DDQN-FL, and Suresh_FDRL at low, medium, and high load.
- **Component ablation (medium and high load):** RA-HFRL with one component removed or changed at a time: no CMI filter (No CMI), no clusters or controller (Flat), model aggregation every 2 episodes (Fixed FL), synchronous training (Sync.), and no TD-error selection (No TD).
- **Sensitivity studies (medium load):**
  - CMI threshold: τ = 0, 0.02 (default), and 0.08, and τ = 0.02 without the critical-event pass.
  - Model-sharing schedule: adaptive (default), always distributing the weights, and fixed aggregation every 2 or 10 episodes.
  - Training strategy: asynchronous (default) and synchronous.

### Statistical analysis

Each evaluation condition uses four paired seeds: 0, 1, 2, and 3. The paper reports means. It compares RA-HFRL with each baseline using paired t-tests with Holm correction across the two baseline comparisons, for each metric and load. For the ablation and sensitivity studies, each variant is compared with the default, with Holm correction over the variants of the same study.

The result files of this repository also contain the standard deviation, the 95% confidence interval, Cohen's dz, and a PDR-constrained Pareto table. The paper does not use these.

The CMI threshold τ = 0.02 was selected through a threshold sweep on the evaluation seeds, so it needs independent validation. The other settings were fixed beforehand by design or on separate tuning seeds numbered 100 or higher.

## 3. Project folder structure

```text
pytorch/
    packet_env.py             Network packet simulator
    hierarchical_train.py     Training pipeline and resource accounting
    tiny_dqn.py               Small DQN model (6-16-1)
    cmi_filter.py             CMI experience filter
    sdn_controller.py         SDN controller
    fedavg.py                 Federated model averaging
    rewards.py                Reward functions
    sim_env.py                Simulation environment
    ra_hfrl_logger.py         Experiment logging
    live_dashboard.py         Live results dashboard
    cluster_viz.py            Cluster visualisation

scripts/
    run_all_experiments.py        Runs all experiments
    run_literature_baselines.py   Runs the two baselines from the paper
    run_studies.py                Runs registered studies
    make_guideline_results.py     Creates tables, figures, and figure data
    make_scaling_report.py        Creates the network-size report
    collect_paper_data.py         Collects paper results into a bundle
    tune_proposed.py              Tunes the proposed method
    verify_fairness.py            Checks comparison fairness
    result_io.py                  Reads and writes result files
    stitch_video.py               Combines video frames
    plot_live_dashboard_offline.py Creates dashboard plots from saved data
    animate_topology.py           Creates network animations
    export_netanim.py             Exports NetAnim data
    plot_topology_from_netanim.py Creates topology plots

tests/
    test_sanity.py            Runs the 35 sanity tests

docs/
    SIMULATION_GUIDE.md       Instructions for running simulations
    METRICS_AND_CLAIMS.md     Meaning and limits of the results
    TUNING_LOG.md             Records how settings were selected
    BASELINES_FROM_PAPERS.md  How the two baselines were adapted

config/
    default.yaml              Default experiment settings

results/
figures/
paper_data_bundle/
    These folders are created or filled when experiments are run.
```

## 4. Limitations

The results must be understood in light of the following limitations.

- **Small evaluation:** The evaluation uses four paired seeds and one simulated network of 60 static nodes. It is a packet-level simulation, not a real deployment.
- **High-load delivery:** Under high load, RA-HFRL had a lower mean PDR and a higher mean delay than both baselines. The differences were not significant, but the cause of the gap is not yet understood.
- **No non-learning baseline in the paper:** The paper compares RA-HFRL only with two federated learning baselines. In the tuning runs of this repository, simple methods without learning, such as ETX and energy-aware ETX, delivered more packets than the learning methods. These runs are not part of the paper. The learning methods mainly differ in how much communication and energy they use. See `docs/METRICS_AND_CLAIMS.md` for the claims that the results support.
- **The CMI threshold needs independent validation:** τ = 0.02 was selected on the evaluation seeds (see above).
- **Drift and timeout are not separated:** The effect of the model-drift trigger was not isolated from the 15-episode aggregation timeout.
- **Short simulation time:** One episode represents about 0.2 seconds of network time and around 135 packets at medium load. A 40-episode run represents about 9 seconds and around 5,000 packets.
- **Network lifetime is not measured:** Each battery has a capacity of 3 J, but no node runs out of energy in the default experiments. Therefore, the experiments compare total energy use. They do not measure how long the network can operate before a node's battery is empty.
- **Simulation values are not real deployment values:** Absolute energy and PDR values may differ from those in a real wireless sensor network. The comparisons between methods in this simulator are the main focus.
- **Some energy values are estimates:** Computing energy is estimated using 1 nJ per multiply-accumulate operation. ACK-frame energy is not included. The processing and memory loads used for CH selection are simulated values. Radio settings, such as transmit power, path-loss exponent, shadowing, and reception probability, are fixed assumptions. They were not measured or varied in these experiments.
- **Baseline methods are re-implemented:** The two baselines from the paper (and the AODV-like method and HierFAVG in this repository) are implemented again in this simulator. They are based on published descriptions, not the original source code.
- **All learning methods use the same starting point:** They begin with the same hop-cost-based initial model. Tuning showed that this starting model already performs well in this simulator. As a result, learning adds only a small improvement over that starting point. See `docs/TUNING_LOG.md`.

<!-- ## 5. How to cite this work

```text
M. Y. Zihad, B. Tanchangya, and M. O. Rahman, "Resource-Aware Hierarchical Federated Reinforcement
Learning for Energy-Efficient Routing in WSNs," [venue and year to be added].
``` -->

# RA-HFRL: Resource-Aware Hierarchical Federated Reinforcement Learning

RA-HFRL is a routing method for wireless sensor and mesh networks. It uses a small Deep Q-Network (DQN) to help each node choose the next node for sending a packet.

The main goal is to reduce the communication and energy needed for learning while keeping packet delivery and delay at a reasonable level.

## Project information

- **Authors:** Md Yasin Zihad and Bhobotosh Tanchangya
- **Supervisor:** Dr. Md. Obaidur Rahman, Professor, Department of CSE, Dhaka University of Engineering & Technology (DUET), Gazipur
- **License:** PolyForm Noncommercial License 1.0.0. See the `LICENSE` file. The software may be used for noncommercial purposes under the license terms. Commercial use is not permitted.

## Main idea

RA-HFRL combines three main ideas:

1. **Compact neighbour information:** Nodes use information that is already available when possible. Only two extra values are added to the routing beacon: a neighbour's queue size and remaining energy.
2. **Selective experience sharing:** A node sends a learning record to its cluster head only when the record is useful enough. Important events, such as link failures and packet drops, are always shared.
3. **Hierarchical model updates:** Cluster heads learn from the records sent by their members. The SDN controller combines cluster-head models when enough useful updates are ready. This avoids sending model updates too often.

The project measures the communication and energy costs of routing and learning. Its results should be understood as simulation results, not as proof of performance in a real network.

## Useful documentation

- `docs/SIMULATION_GUIDE.md` explains how to run the simulations.
- `docs/METRICS_AND_CLAIMS.md` explains what the results do and do not show.
- `docs/TUNING_LOG.md` explains how the default settings were selected.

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

The test command runs the project's 35 sanity tests. The experiment command runs the full experiment set using four evaluation seeds and creates tables, figures, and figure data.

If the other experiments have already been completed and you only need to run the three literature baselines, use:

```bash
python3 scripts/run_literature_baselines.py --workers 4
```

## 1. How the method works

### Small DQN model

RA-HFRL uses one small neural network to score each possible next-hop neighbour. The network has the structure **6 -> 16 -> 1** and contains **129 parameters**.

For each neighbour, the network receives six input values. The node chooses the valid neighbour with the highest score. Invalid neighbours are ignored. The same network weights are used for every neighbour, so the model remains small even when a node has many neighbours.

All input values are limited to the range 0 to 1 using fixed physical ranges.

| Input | Meaning | Source | Extra data |
|---|---|---|---|
| `Q_i` | Neighbour's queue usage | Routing beacon | 1 byte |
| `E_i` | Neighbour's remaining energy | Routing beacon | 1 byte |
| `ETX_i` | Expected number of transmissions on the link | Local ACK statistics | None |
| `D_i` | Time taken to send a packet and receive its ACK | Local measurement | None |
| `E_own` | This node's remaining energy | Local measurement | None |
| `H_i` | Neighbour's hop distance from the sink | Existing routing beacon header | None |

### Neighbour information in routing beacons

The method reuses the existing routing beacon. It adds only two bytes of information: the neighbour's queue usage and remaining energy.

The feature study compares the hop-distance input (`H_i`) with other possible inputs, including RSSI link quality and path cost. The beacon study measures the cost of different beacon fields and beacon intervals.

### Event-aware CMI filtering

Each node checks how much the features of a routing event have changed. This score is called CMI.

A node sends an experience to its cluster head only when its CMI score reaches the selected threshold. However, important events are always sent, even if their score is below the threshold.

Important events include:

- A link failure or packet drop after all MAC attempts fail.
- A route failure, when the selected next hop cannot forward the packet.
- Congestion, when the next-hop queue is more than 80% full.
- Loss of a neighbour.

This rule helps prevent the filter from removing experiences that are important for learning how to avoid failures.

### Learning from useful experiences

The method uses a target network to calculate the TD error. The calculation uses the possible next-hop choices at the next node.

If a packet has reached its final result (delivered or dropped), the learning target is the reward. A packet sent into a dead end is not counted as delivered.

The cluster head keeps the half of the experiences with the highest TD errors for the second learning stage.

### Preventing routing loops

A node can select only neighbours that are closer to the gateway, based on hop count. It also cannot send a packet to a node that is already listed in that packet's path.

The simulator counts routing-loop events using `pkt_loop_events`. This count must be zero in every run, and the tests check this condition.

### Choosing cluster heads

The SDN controller selects cluster heads by considering their available energy and CPU capacity, as well as link quality. It limits the number of cluster heads and uses selection rules to reduce frequent changes between cluster heads.

Cluster roles are reviewed again after a number of episodes.

Learning does not stop packet forwarding. A cluster head trains its model using the records received from member nodes. Updated model weights are sent between forwarding decisions, so packet forwarding does not have to wait for training.

### Hierarchical federated learning

The learning process follows this order:

1. Member nodes send selected experience records to their cluster head.
2. Cluster heads train their local models.
3. Ready cluster heads send their models to the SDN controller.
4. The SDN controller combines the submitted models using FedAvg.
5. The updated global model is sent back to participating cluster heads.
6. Cluster heads send updated weights to their members when the change is large enough.

The SDN controller does not combine models after every round. A cluster head is ready only after it has completed the required number of training updates and its model has changed enough from the global model.

The controller performs aggregation when enough cluster heads are ready. A safety update is also made if the maximum allowed waiting period is reached.

Only participating cluster heads upload and receive the global update. A cluster head sends new weights to its members only when the change is large enough.

The setting `fl_mode="periodic"` can be used to restore fixed-interval FedAvg for comparison.

### Counting energy use

The simulator counts energy used for:

- Sending and receiving data packets.
- Sending and receiving routing beacons.
- SDN reports, health messages, and cluster-role messages.
- AODV route discovery.
- Sending experience records from members to cluster heads.
- Uploading and broadcasting federated-learning models.
- Sending updated model weights from cluster heads to members.
- DQN prediction and training.
- Preparing TD-error values.
- CMI filtering.

The simulator estimates computing energy using an assumption of 1 nJ per multiply-accumulate operation. This value is modelled; it was not measured on real hardware.

The non-learning baseline methods are also charged for their beacon, route-discovery, and basic decision-computing costs. This helps make the comparisons fair.

## 2. Baseline methods and ablation studies

The project compares RA-HFRL with several other routing and learning methods.

| Group | Methods |
|---|---|
| Methods without learning | AODV-like routing, ETX shortest path, energy-aware ETX, minimum-hop routing, geographic greedy routing, best-link greedy routing, and random routing |
| Learning and federated learning | Flat DQN, DQN without federated learning (cluster-head local learning), FedAvg-cloud, and HierFAVG |
| Re-implemented research methods | `manogaran_ddqn_fl`, `suresh_fdrl`, and `fedada` |
| Ablation studies | Variants with one or more RA-HFRL components removed or changed |
| Parameter studies | Studies of beacon settings, federated-learning settings, CMI threshold, input features, cluster-head selection, replay method, reward weights, network size, and synchronous versus asynchronous learning |

The three research methods are re-implemented from their published descriptions. They are not the original authors' source-code implementations. More details are available in `docs/BASELINES_FROM_PAPERS.md`.

The ablation studies remove or change parts of RA-HFRL to examine their effects. These include CMI filtering, critical-event handling, TD-error replay, non-blocking learning, federated learning, adaptive aggregation, SDN-based cluster-head selection, clustering, beacon information, the target network, and the hop-distance input.

The additive study adds components one at a time:

`naive -> +CMI -> +TD -> +async -> +SDN`

The network-size study uses 30, 60, 120, and 240 nodes. It keeps network density and the traffic load per node constant.

### Statistical analysis

Each evaluation condition uses four seeds: 0, 1, 2, and 3. The results report the mean, standard deviation, and 95% confidence interval.

Paired t-tests compare each method with the reference method. The Holm correction is used to adjust for multiple tests, and Cohen's dz is reported as an effect-size measure.

The project also uses a PDR-constrained Pareto analysis. A condition is treated as acceptable in this analysis if its PDR is at least 95% of the highest mean PDR.

Separate seeds numbered 100 or higher are used for tuning.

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
    run_literature_baselines.py   Runs the three literature baselines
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

config/
    default.yaml              Default experiment settings

results/
figures/
paper_data_bundle/
    These folders are created or filled when experiments are run.
```

## 4. Limitations

The results must be understood in light of the following limitations.

- **Short simulation time:** One episode represents about 0.2 seconds of network time and around 135 packets at medium load. A 40-episode run represents about 9 seconds and around 5,000 packets. The low, medium, and high loads are 4, 10, and 20 packets per second per active node.
- **Network lifetime is not measured:** Each battery starts with 3 J, but no node runs out of energy in the default experiments. Therefore, the experiments compare total energy use; they do not measure how long the network can operate before a node's battery is empty.
- **Simulation values are not real deployment values:** Absolute energy and PDR values may differ from those in a real wireless sensor network. The comparisons between methods in this simulator are the main focus.
- **Some energy values are estimates:** Computing energy is estimated using 1 nJ per multiply-accumulate operation. ACK-frame energy is not included. Radio settings, such as transmit power, path-loss exponent, shadowing, and reception probability, are fixed assumptions. They were not measured or varied in these experiments.
- **Some baseline methods are re-implemented:** The AODV-like method, HierFAVG, and the three literature baselines are implemented again in this simulator. They are based on published descriptions, not the original source code. Where a paper does not specify a setting, the project uses the corresponding HierFAVG setting. See `docs/BASELINES_FROM_PAPERS.md` for details.
- **All learning methods use the same starting point:** They begin with the same hop-cost-based initial model. Tuning showed that this starting model already performs well in this simulator. As a result, learning adds only a small improvement over that starting point. See `docs/TUNING_LOG.md`.
- **The results do not show that learning always delivers more packets:** Simple methods without learning, such as ETX and energy-aware ETX, are strong comparisons. In the tuning runs, they delivered more packets than the learning methods. The learning methods mainly differ in how much communication and energy they use. See `docs/METRICS_AND_CLAIMS.md` for the claims supported by the results.

<!-- ## 5. How to cite this work

```text
M. Y. Zihad and B. Tanchangya, "Resource-Aware Hierarchical Federated Reinforcement Learning for
Communication and Energy-Efficient Routing in Wireless Sensor Networks," BSc thesis, Dept. of CSE,
DUET Gazipur, 2026.
``` -->

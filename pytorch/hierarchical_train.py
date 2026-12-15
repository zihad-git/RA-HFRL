"""
RA-HFRL — hierarchical training loop (the actual full pipeline)

This is what was MISSING before: FedAvg was tested in isolation but never
actually used during training. This module fixes that.

REAL PIPELINE, as implemented here:

  SDN elects Cluster Heads (adaptive, health-aware)
        |
  each Member Node's routing event -> assigned to its Cluster Head
        |
  Stage 1: CMI filter (runs "at the node" - cheap, discards low-importance
           events before they count toward any Cluster Head's data)
        |
  Stage 2: TD-error ranking ("at the Cluster Head" - each CH keeps a LOCAL
           replay buffer of only the experiences from ITS OWN members,
           ranks by TD-error, trains its OWN LOCAL model)
        |
  every `fedavg_round_episodes` episodes: SDN Server collects all Cluster
  Heads' local models, runs FedAvg (weighted by each CH's local sample
  count), and BROADCASTS the merged global model back down - every
  Cluster Head's local model is reset to this global model to start the
  next round. This is the actual Member Node -> CH -> SDN Server ->
  broadcast loop, not just a standalone tested function.

Forwarding decisions (routing) always use the CURRENT local model of
whichever Cluster Head a node belongs to. The async pipeline still
applies: forwarding never waits on a training step (see pipeline_mode).

PER-NODE TRACKING: every event is logged with which node produced it,
so you get real per-node packet counts, per-node CMI keep/discard, and
(via cluster membership) per-node contribution to TD-error-surviving
training data - this is what the experiment scripts export to CSV.
"""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ra_hfrl_logger import RunLogger  # noqa: E402

from tiny_dqn import (epsilon_greedy_action, masked_max_q, GAMMA,
                      CandidateDQN, warm_start_candidate_dqn, masked_max_q_batch, masked_double_q_batch)
from cmi_filter import compute_cmi
from fedavg import fedavg
from sdn_controller import SDNController
from packet_env import PacketRoutingEnv

# First-order radio model (Heinzelman et al.). The energy of every logged message (experience records, SDN control,
# model upload / broadcast / delivery) is DEDUCTED from the node batteries through env.charge_energy(); the MCU compute
# energy (inference / training / filter) is a modelled add-on (E_OP_J) - label it "modelled" in the paper.
CTRL_HEALTH_BYTES = 16   # SDN control plane: one health report (E, CPU, RAM) per node per re-tiering
CTRL_ROLE_BYTES = 8      # SDN control plane: one role/cluster-assignment message per node
OPS_INFER = 129          # multiply-accumulates of one forward pass of the shared 6-16-1 model for ONE candidate row (updated from the model)
OPS_CMI = 20             # ~20 instructions per CMI score
E_OP_J = 1e-9            # ASSUMED energy per MAC/instruction on a small MCU (modelled, not measured)
E_ELEC_J_PER_BIT = 50e-9
EPS_AMP_J_PER_BIT_M2 = 100e-12


def _server_step(prev, new, beta: float):
    """theta <- prev + beta * (new - prev): plain FedAvg for beta = 1, damped server update for beta < 1 (Suresh et al.: theta_g = theta_g + beta * grad)."""
    return {k: (prev[k].detach().clone() + beta * (new[k] - prev[k])) if torch.is_floating_point(new[k]) else new[k] for k in new}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tx_energy_j(n_bytes: int, dist_m: float) -> float:
    bits = n_bytes * 8
    return bits * (E_ELEC_J_PER_BIT + EPS_AMP_J_PER_BIT_M2 * dist_m ** 2)


def _rx_energy_j(n_bytes: int) -> float:
    return n_bytes * 8 * E_ELEC_J_PER_BIT


def _stat(arr, fn, scale=1.0, nd=5):
    return round(float(fn(arr)) * scale, nd) if len(arr) else 0.0


def _flat(sd):
    return torch.cat([v.detach().flatten().float() for v in sd.values()])


def _rel_drift(sd_a, sd_b):
    """relative L2 distance ||a-b|| / ||b|| between two weight sets (inf when b is missing)"""
    if sd_a is None or sd_b is None:
        return float("inf")
    fa, fb = _flat(sd_a), _flat(sd_b)
    return float((fa - fb).norm() / (fb.norm() + 1e-8))


def run_hierarchical_training(
    n_nodes: int = 60,
    traffic_load: str = "medium",
    threshold: float = 0.02,               # CMI threshold on the candidate-feature change score
    keep_fraction: float = 0.5,            # Stage-2 (TD-error) keep fraction
    episodes: int = 40,
    steps_per_episode: int = 200,
    seed: int = 0,
    lr: float = 3e-4,
    batch_size: int = 16,
    gamma: float = GAMMA,                  # RL discount factor of the Bellman target
    epsilon: float = 0.05,
    epsilon_decay: bool = True,
    epsilon_min: float = 0.01,
    fedavg_round_episodes: int = 10,       # fl_mode="periodic": aggregate every N episodes
    use_sdn: bool = True,
    sdn_mode: str = "adaptive",
    use_cmi: bool = True,
    use_td_error: bool = True,
    pipeline_mode: str = "async",
    async_round_len: int = 300,            # events between two refreshes of the members' forwarding copy
    sdn_energy_threshold: float = 0.70,
    sdn_cpu_threshold: float = 0.40,
    sdn_energy_max_j: float = 3.0,
    phase: str = "full_simulation",
    extra_tag: str = None,
    live_callback=None,
    train_trigger: str = "every_event",    # "every_event" | "on_candidate" (CH trains only when a NEW record arrives)
    base_dir: str = None,                  # where results are written
    ch_selection: str = "link_aware",      # threshold | threshold_capped | random_capped | energy_only_capped | link_aware
    max_chs: int = 6,                      # CH cap for the capped / link_aware modes
    replay_mode: str = None,               # uniform | td_topk | per  (None -> td_topk if use_td_error else uniform)
    per_alpha: float = 0.6,
    per_beta: float = 0.4,
    packet_reward_weights: tuple = (0.3, 0.45, 0.1, 0.15),   # (alpha, beta, gamma_r, eta) of the reward
    learning_scheme: str = "ch_central",   # baselines (Liu et al., "Client-Edge-Cloud Hierarchical FL"):
                                           #  ch_central  = RA-HFRL: members send filtered experiences, CHs train (default)
                                           #  hierfavg    = every node trains its OWN model; edge (CH) averages every kappa1
                                           #                local updates/client, cloud (gateway) every kappa2 edge rounds
                                           #  fedavg_cloud= every node trains its own model; all upload to the gateway every
                                           #                kappa1*kappa2 updates/client (no clustering)
                                           # Client schemes force: no CMI, uniform replay, sync pipeline, no experience records.
    kappa1: int = 10,
    kappa2: int = 2,
    # ---------------- literature baselines (re-implemented mechanisms, see docs/BASELINES_FROM_PAPERS.md) ----------------
    n_hidden: int = 16,                    # hidden units of the candidate network (16 = the proposed tiny model; larger = bigger FL messages + compute)
    double_dqn: bool = False,              # Double-DQN bootstrap (online net selects, target net evaluates)   [Manogaran et al. 2025]
    server_lr: float = 1.0,                # aggregation step  theta <- theta + beta * (mean(theta_i) - theta);  1.0 = plain FedAvg  [Suresh et al. 2024]
    fedada: bool = False,                  # adapt (kappa1, kappa2) after every cloud round from measured gradient statistics [FedAda, Zhong et al. 2024]
    fedada_pmin: int = 2,
    fedada_pmax: int = 40,
    fedada_u: float = 0.2,                 # q = u * p  (edge rounds per cloud round = u * local iterations per edge round, q < p)
    cloud_trigger: str = "all_chs",        # hierfavg: "all_chs" = every current head has >= kappa2 edge rounds (HierFAVG);
                                           #           "pooled"  = edge rounds pooled over the heads reach kappa2 per head (robust to head rotation)
    # ---------------- state / beacon options ----------------
    extra_feats: tuple = ("hop",),         # input(s) beyond [Q_i,E_i,ETX_i,D_i,E_own]: hop (H_i) | pcost | cong | rssi (link quality)
    beacon_meta: tuple = ("queue", "energy"),   # metadata added to the EXISTING beacon: only what cannot be measured locally; () = none
    beacon_interval_s: float = 0.5,        # routing beacon period (simulated and charged)
    beacon_trigger: bool = False,          # event-triggered extra beacon when the queue moved a lot
    sdn_push_interval_s: float = 0.0,      # >0: SDN congestion view reaches nodes by a charged periodic push (+ event-triggered reports)
    cont_congestion: bool = False,         # reward uses the next hop's continuous queue occupancy
    # ---------------- learning options ----------------
    critical_events: bool = True,          # CMI never discards packet-drop / link-failure / route-failure / congestion / neighbour-loss events
    critical_keep_prob: float = 1.0,       # <1: keep only this fraction of critical events (bounds the traffic they add)
    target_net: bool = True,               # Bellman target from a periodically synchronised target network
    target_sync: int = 50,                 # train steps between target-network syncs
    # ---------------- federated-learning communication ----------------
    fl_mode: str = "adaptive",             # "adaptive": aggregate only on an update condition | "periodic": every fedavg_round_episodes
    fl_min_updates: int = 300,             # a CH is READY to upload when it did >= this many train steps since its last upload ...
    fl_drift_thr: float = 0.20,            # ... AND its model moved >= this (relative L2) from the last global model
    fl_min_chs: int = 2,                   # SDN aggregates when >= this many CHs are ready (or all CHs if fewer)
    fl_min_gap_episodes: int = 2,          # never aggregate more often than this
    fl_max_gap_episodes: int = 15,         # safety: after this many silent episodes aggregate whichever CHs have updates
    fl_deliver_drift_thr: float = 0.10,    # CH -> members forwarding-weight delivery only if the weights moved >= this
    count_fwd_delivery: bool = True,       # charge the CH -> member delivery of refreshed forwarding weights
    model_bytes_per_param: int = 4,        # 4 = float32 model messages (all methods alike); 1 = int8
    hysteresis: float = 0.0,               # SDN CH hysteresis margin (energy/CPU)
    incumbent_bonus: float = 0.0,          # SDN link-aware score bonus for a sitting CH
    area_size: float = None,               # side of the square deployment area (None = 400 m)
    retier_every: int = 5,                 # SDN polls health + re-elects CHs every N episodes
    max_cands: int = 6,                    # candidate slots K
    warm_start: bool = True,               # initial global model ranks neighbours by a generic hop-cost prior (ALL learning methods)
    matched_events: bool = True,           # True = epsilon-greedy uses its OWN RNG, so every condition with the same seed
                                           # sees the IDENTICAL stream of routing events, link qualities, topology and batteries.
):
    if train_trigger not in ("every_event", "on_candidate"):
        raise ValueError("train_trigger must be 'every_event' or 'on_candidate'")
    if learning_scheme not in ("ch_central", "hierfavg", "fedavg_cloud"):
        raise ValueError("learning_scheme must be ch_central | hierfavg | fedavg_cloud")
    if fl_mode not in ("adaptive", "periodic"):
        raise ValueError("fl_mode must be adaptive | periodic")
    if fedada and learning_scheme != "hierfavg":
        raise ValueError("fedada adapts the HierFAVG schedule: use learning_scheme='hierfavg'")
    if cloud_trigger not in ("all_chs", "pooled"):
        raise ValueError("cloud_trigger must be all_chs | pooled")
    if double_dqn and not target_net:
        raise ValueError("double_dqn needs target_net=True")
    client_scheme = learning_scheme != "ch_central"
    if client_scheme:                      # forced switches (documented in config.json)
        use_cmi, replay_mode, pipeline_mode = False, "uniform", "sync"
        if learning_scheme == "fedavg_cloud":
            use_sdn = False                # no clustering: every node talks to the gateway
        elif not use_sdn:
            raise ValueError("hierfavg needs use_sdn=True (Cluster Heads are the edge servers)")
    if replay_mode is None:
        replay_mode = "td_topk" if use_td_error else "uniform"
    if replay_mode not in ("uniform", "td_topk", "per"):
        raise ValueError("replay_mode must be uniform | td_topk | per")
    use_td_error = replay_mode != "uniform"
    K_slots = int(max_cands)
    extra_feats = tuple(extra_feats or ())      # () = the 5 local base features only
    beacon_meta = tuple(beacon_meta or ())
    n_feat = 5 + len(extra_feats)
    set_seed(seed)

    log = RunLogger(
        phase=phase, seed=seed, extra_tag=extra_tag, base_dir=base_dir,
        config=dict(n_nodes=n_nodes, traffic_load=traffic_load, threshold=threshold,
                    keep_fraction=keep_fraction, episodes=episodes, gamma=gamma,
                    steps_per_episode=steps_per_episode, lr=lr, batch_size=batch_size,
                    epsilon=epsilon, epsilon_decay=epsilon_decay, epsilon_min=epsilon_min,
                    fedavg_round_episodes=fedavg_round_episodes, use_sdn=use_sdn,
                    sdn_mode=sdn_mode, use_cmi=use_cmi, use_td_error=use_td_error,
                    pipeline_mode=pipeline_mode, async_round_len=async_round_len,
                    sdn_energy_threshold=sdn_energy_threshold, sdn_cpu_threshold=sdn_cpu_threshold,
                    train_trigger=train_trigger, env_backend="packet",
                    ch_selection=ch_selection, max_chs=max_chs, replay_mode=replay_mode,
                    per_alpha=per_alpha, per_beta=per_beta, matched_events=matched_events,
                    learning_scheme=learning_scheme, kappa1=kappa1, kappa2=kappa2,
                    n_hidden=n_hidden, double_dqn=double_dqn, server_lr=server_lr, fedada=fedada, cloud_trigger=cloud_trigger,
                    packet_reward_weights=list(packet_reward_weights) if packet_reward_weights else None,
                    model=f"shared {n_feat}-{n_hidden}-1 candidate DQN", extra_feats=list(extra_feats), beacon_meta=list(beacon_meta),
                    beacon_interval_s=beacon_interval_s, beacon_trigger=beacon_trigger,
                    sdn_push_interval_s=sdn_push_interval_s, cont_congestion=cont_congestion, critical_events=critical_events,
                    critical_keep_prob=critical_keep_prob, target_net=target_net, target_sync=target_sync,
                    fl_mode=fl_mode, fl_min_updates=fl_min_updates, fl_drift_thr=fl_drift_thr, fl_min_chs=fl_min_chs,
                    fl_min_gap_episodes=fl_min_gap_episodes, fl_max_gap_episodes=fl_max_gap_episodes,
                    fl_deliver_drift_thr=fl_deliver_drift_thr,
                    count_fwd_delivery=count_fwd_delivery, model_bytes_per_param=model_bytes_per_param,
                    hysteresis=hysteresis, incumbent_bonus=incumbent_bonus, max_cands=K_slots, warm_start=warm_start,
                    retier_every=retier_every, area_size=area_size),
    )

    # packet-level multi-hop simulator (pytorch/packet_env.py): measured PDR / E2E delay / throughput / energy, and
    # beacons + experience + control + model traffic are DEDUCTED from the batteries
    EnvClass = PacketRoutingEnv
    env_kwargs = dict(traffic_load=traffic_load, max_cands=K_slots, extra_feats=extra_feats,
                      beacon_interval_s=beacon_interval_s, beacon_fields=beacon_meta,
                      beacon_trigger=beacon_trigger, sdn_push_interval_s=sdn_push_interval_s,
                      cont_congestion=cont_congestion, area_size=area_size)
    if packet_reward_weights:
        from rewards import RewardWeights
        env_kwargs["reward_weights"] = RewardWeights(*packet_reward_weights)

    if use_sdn:
        sdn = SDNController(n_nodes=n_nodes, seed=seed,
                            energy_threshold=sdn_energy_threshold, cpu_threshold=sdn_cpu_threshold,
                            selection_mode=ch_selection, max_chs=max_chs,
                            hysteresis=hysteresis, incumbent_bonus=incumbent_bonus)
        env = EnvClass(n_nodes=n_nodes, seed=seed,
                       sdn_controller=sdn, sdn_retier_every_episode=(sdn_mode == "adaptive"),
                       energy_max_j=sdn_energy_max_j, **env_kwargs)
        cluster_heads = sorted(sdn.cluster_heads)
    else:
        sdn = None
        env = EnvClass(n_nodes=n_nodes, seed=seed,
                       sdn_controller=None, energy_max_j=sdn_energy_max_j, **env_kwargs)
        cluster_heads = [0]

    env.retier_every = retier_every
    charge = getattr(env, "charge_energy", None)      # only the packet env deducts overhead energy

    def ch_of(node_id: int) -> int:
        if not use_sdn:
            return 0
        return sdn.cluster_head_of(node_id)

    for nid, (x, y) in env.positions.items():
        log.log_row("node_positions", {"node_id": nid, "x": x, "y": y})
    gw_xy = (getattr(env, "area_size", 400.0) / 2.0,) * 2   # gateway at area centre

    def dist(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    # delivered flag (PDR term) - same rule as reward_for_action()
    if hasattr(env, "delivered_for_action"):
        delivered_fn = env.delivered_for_action
    else:
        delivered_fn = lambda st, a: float(st.slot_quality[a]) >= 0.5

    act_rng = random.Random(seed + 777) if matched_events else env.rng
    global_model = CandidateDQN(n_feat, n_hidden)
    if warm_start:
        warm_start_candidate_dqn(global_model, env.feature_names)
    with torch.no_grad():     # warm-up so one-off start-up cost never pollutes latency stats
        for _ in range(3):
            global_model(torch.zeros(n_feat))
    MODEL_PARAMS = sum(p_.numel() for p_ in global_model.parameters())   # 129 for the 6-16-1 model
    MODEL_BYTES_FP32 = MODEL_PARAMS * int(model_bytes_per_param)      # ONE model message (same for every method)
    OPS_INFER = MODEL_PARAMS                                         # multiply-accumulates of one forward pass of ONE row
    local_models, local_opts, local_buffers, forward_models, target_models = {}, {}, {}, {}, {}
    train_count = {}
    use_tgt = bool(target_net)
    kap1, kap2 = int(kappa1), int(kappa2)         # current schedule (constant, except for fedada)
    gstat, sig2_acc, L_acc, fedada_ref, fa_ema = {}, [], [], [None], [None, None]
    kappa_trace = []

    def get_ch_state(ch: int):
        if ch not in local_models:
            local_models[ch] = copy.deepcopy(global_model)
            local_opts[ch] = torch.optim.Adam(local_models[ch].parameters(), lr=lr)
            local_buffers[ch] = []
            forward_models[ch] = copy.deepcopy(global_model)
            if use_tgt:
                target_models[ch] = copy.deepcopy(global_model)
        return local_models[ch], local_opts[ch], local_buffers[ch], forward_models[ch]

    def load_into(lrn: int, sd):
        """aggregated weights -> learner `lrn` (online model, and its target network stays consistent)."""
        get_ch_state(lrn)[0].load_state_dict(sd)
        if use_tgt:
            target_models[lrn].load_state_dict(sd)

    def q_of(model, st):
        """Q-values of every slot: the shared net scores each neighbour row with the SAME weights."""
        return model(st.cand_feats)

    def rec_bytes(st):
        """bytes of ONE experience record on the radio: ids + chosen row + action + reward
        + the NEXT hop's candidate rows (needed for the Bellman target), 16-bit fixed point per value."""
        n_next = int(st.next_cand_mask.sum().item())
        return 4 + 2 * n_feat + 1 + 2 + 1 + n_next * 2 * n_feat

    loss_fn = nn.MSELoss()

    # ---------- model-exchange helpers (HierFAVG / FedAvg-cloud); same radio model & charge() as RA-HFRL ----------
    def _xy(x):
        return gw_xy if x == "gw" else env.positions[x]

    def model_unicast(src, dst):
        """one 656 B model message; returns estimated tx+rx energy. Sender pays tx, node receivers pay rx; gateway is mains-powered."""
        etx = _tx_energy_j(MODEL_BYTES_FP32, dist(_xy(src), _xy(dst)))
        erx = _rx_energy_j(MODEL_BYTES_FP32)
        if charge:
            if src != "gw":
                charge(src, etx)
            if dst != "gw":
                charge(dst, erx)
        return etx + erx

    def model_broadcast(src, receivers):
        """ONE transmission at the farthest receiver's distance + one rx per receiver."""
        if not receivers:
            return 0.0
        far = max(dist(_xy(src), _xy(r)) for r in receivers)
        etx = _tx_energy_j(MODEL_BYTES_FP32, far)
        erx = _rx_energy_j(MODEL_BYTES_FP32)
        if charge:
            if src != "gw":
                charge(src, etx)
            for r in receivers:
                if r != "gw":
                    charge(r, erx)
        return etx + erx * len(receivers)

    def deliver_weights(ch_id, acc):
        """CH -> its Member Nodes: ONE broadcast of the refreshed forwarding weights (the members route with this copy).
        The v9 paper omitted this cost; the guideline requires B_FL = B(member->CH) + B(CH->SDN) + B(SDN->nodes)."""
        nonlocal total_fwd_bytes, total_fwd_pkts
        if not (count_fwd_delivery and use_sdn and not client_scheme):
            return
        mem = [i for i, c in sdn.member_of.items() if c == ch_id and i != ch_id]
        if not mem:
            return
        _e = model_broadcast(ch_id, mem)
        acc["comm_e"] += _e
        acc["e_fl"] += _e
        acc["fw"] = acc.get("fw", 0) + MODEL_BYTES_FP32
        acc["fw_p"] = acc.get("fw_p", 0) + 1
        total_fwd_bytes += MODEL_BYTES_FP32
        total_fwd_pkts += 1

    delivered_sd = {}                      # weights last delivered to each CH's members (adaptive delivery compares against this)

    def maybe_deliver(ch_id, acc, sd):
        """CH -> members: refresh the members' forwarding copy ONLY when the weights moved enough (adaptive FL), then charge it.
        Returns True when the copy was refreshed."""
        nonlocal n_deliveries, n_deliveries_skipped
        if fl_mode == "adaptive" and _rel_drift(sd, delivered_sd.get(ch_id)) < fl_deliver_drift_thr:
            n_deliveries_skipped += 1
            return False
        delivered_sd[ch_id] = {k: v.detach().clone() for k, v in sd.items()}
        deliver_weights(ch_id, acc)
        n_deliveries += 1
        return True

    edge_updates, edge_rounds, edge_model, edge_samples = {}, {}, {}, {}
    cloud_updates = [0]
    agg = dict(edge_rounds=0, cloud_rounds=0)

    node_stats = {i: dict(n_events=0, n_cmi_kept=0, n_cmi_discarded=0,
                           n_td_kept=0, n_td_kept_unique=0,
                           ch_records_received=0, ch_train_steps=0)
                  for i in range(n_nodes)}
    node_unique_used_exp_ids = {i: set() for i in range(n_nodes)}
    _next_exp_id = [0]
    ch_event_counters = {}
    init_energy = [env.nodes[i].energy_j for i in range(n_nodes)]
    energy_max = [env.nodes[i].energy_max_j for i in range(n_nodes)]
    first_dead_ep = None

    # ---- run-level accumulators ----
    n_events_total = 0
    n_stage1_kept_total = 0
    n_delivered_total = 0
    lat_infer, lat_event, lat_fwd, cmi_times = [], [], [], []
    e2e_delays, all_delays = [], []
    training_times = []
    episode_rewards, episode_pdrs = [], []
    ep_rows = []
    cmi_scores_run = []
    ch_received_cum, ch_train_cum = {}, {}
    ch_buf_occ_samples = []
    total_exp_tx_bytes = total_model_up_bytes = total_model_down_bytes = 0
    total_exp_tx_pkts = total_model_up_pkts = total_model_down_pkts = 0
    total_comm_energy_j = 0.0
    total_train_steps = 0
    fedavg_rounds_done = 0
    members_of = {}
    tm = dict(cmi=[], td=[], sel=[], upd=[], sync=[])      # per-event component timings (s; 0 if not run)
    total_ctrl_bytes = total_ctrl_pkts = 0
    total_ops_inf = total_ops_trn = total_ops_flt = 0
    tot_e_rec = tot_e_fl = tot_e_ctl = 0.0           # radio energy of: member->CH records | FL models + weight delivery | SDN health/role control
    n_fl_checks = n_fl_rounds_skipped = n_deliveries = n_deliveries_skipped = 0
    crit_kind = dict(link_failure=0, route_failure=0, congestion=0, neighbour_loss=0)
    steps_at_upload = {}
    last_round_ep = -1
    total_fwd_bytes = total_fwd_pkts = 0           # CH -> member delivery of refreshed forwarding weights
    total_rec_bytes_all = 0                        # what ALL records would cost with no filter
    n_critical_events = n_kept_by_critical = 0
    crit_rng = random.Random(seed + 999)
    ops_decisions, n_valid_sum = 0, 0
    ch_energy_eps, ch_cpu_eps, elig_eps = [], [], []
    pipeline_start = time.time()

    for ep in range(episodes):
        env.reset_episode()
        ep_reward = 0.0
        if epsilon_decay and episodes > 1:
            current_epsilon = epsilon - (ep / (episodes - 1)) * (epsilon - epsilon_min)
        else:
            current_epsilon = epsilon

        current_chs = sdn.cluster_heads if sdn is not None else set()
        energy_rows = [{"episode": ep, "node_id": nid,
                        "energy_frac": round(env.nodes[nid].energy_j / env.nodes[nid].energy_max_j, 5),
                        "is_cluster_head": nid in current_chs} for nid in range(n_nodes)]
        log.log_rows("energy_timeline", energy_rows)

        # per-episode accumulators
        a = dict(events=0, kept=0, delivered=0, delay_deliv=[], delay_all=[],
                 exp_bytes=0, exp_pkts=0, comm_e=0.0, train_steps=0, train_ms=0.0,
                 infer=[], event=[], fwd=[], cmi_t=[], ctrl_bytes=0, ctrl_pkts=0, ops_inf=0, ops_trn=0, ops_flt=0,
                 e_rec=0.0, e_fl=0.0, e_ctl=0.0, mu=0, mu_p=0, md=0, md_p=0)
        # ---- SDN control-plane overhead + CH health at this episode's re-tiering ----
        if sdn is not None:
            if ep == 0 or (sdn_mode == "adaptive" and ep % max(1, retier_every) == 0):
                for nid in range(n_nodes):
                    d_gw = dist(env.positions[nid], gw_xy)
                    a["ctrl_bytes"] += CTRL_HEALTH_BYTES + CTRL_ROLE_BYTES
                    a["ctrl_pkts"] += 2
                    _ec = (_tx_energy_j(CTRL_HEALTH_BYTES, d_gw) + _rx_energy_j(CTRL_HEALTH_BYTES)
                           + _tx_energy_j(CTRL_ROLE_BYTES, d_gw) + _rx_energy_j(CTRL_ROLE_BYTES))
                    a["comm_e"] += _ec
                    a["e_ctl"] += _ec
                    if charge:
                        charge(nid, _ec)
            _chs = sorted(sdn.cluster_heads)
            ch_e_now = float(np.mean([sdn.last_health[c].energy_frac for c in _chs])) if sdn.last_health and _chs else float("nan")
            ch_c_now = float(np.mean([sdn.last_health[c].cpu_load for c in _chs])) if sdn.last_health and _chs else float("nan")
            n_elig_now = sdn.last_n_eligible
        else:
            ch_e_now = float(env.nodes[0].energy_j / env.nodes[0].energy_max_j)
            ch_c_now = float("nan")
            n_elig_now = 1
        total_ctrl_bytes += a["ctrl_bytes"]; total_ctrl_pkts += a["ctrl_pkts"]
        ch_energy_eps.append(ch_e_now); ch_cpu_eps.append(ch_c_now); elig_eps.append(n_elig_now)
        if learning_scheme == "hierfavg":
            members_of = {}
            for _n in range(n_nodes):
                members_of.setdefault(ch_of(_n), []).append(_n)
        ch_ep = {}   # ch -> dict(received, train_steps, train_ms)
        event_rows = []

        for step_i in range(steps_per_episode):
            step_data = env.step()
            node_id = step_data.node_id
            ch = ch_of(node_id)
            lrn = node_id if client_scheme else ch      # who owns the model / replay buffer
            n_events_total += 1
            a["events"] += 1
            node_stats[node_id]["n_events"] += 1
            _, _, _, fwd = get_ch_state(lrn)
            fmodel = fwd if pipeline_mode == "async" else get_ch_state(lrn)[0]

            # ---------- forwarding decision (T_arr -> T_sel) ----------
            t_arr = time.perf_counter()
            with torch.no_grad():
                q = q_of(fmodel, step_data)
            action = epsilon_greedy_action(q, step_data.valid_mask, current_epsilon, act_rng)
            t_sel = time.perf_counter()
            infer_s = t_sel - t_arr
            n_valid_now = int(step_data.valid_mask.sum().item())
            n_valid_sum += n_valid_now
            ops_decisions += 1
            a["ops_inf"] += OPS_INFER * n_valid_now                       # one forward pass per valid neighbour

            reward = env.reward_for_action(step_data, action)   # environment, not node work
            ep_reward += reward
            delivered = bool(delivered_fn(step_data, action))
            delay_ms = float(step_data.delay_ms)
            n_delivered_total += int(delivered)
            a["delivered"] += int(delivered)
            a["delay_all"].append(delay_ms)
            all_delays.append(delay_ms)
            if delivered:
                a["delay_deliv"].append(delay_ms)
                e2e_delays.append(delay_ms)

            # ---------- Stage 1: CMI (timed: node-side work) ----------
            cmi_s = 0.0
            cmi_score = float("nan")
            if use_cmi:
                t1 = time.perf_counter()
                cmi_score = compute_cmi(step_data.event_meta)
                stage1_keep = cmi_score >= threshold
                cmi_s = time.perf_counter() - t1
                if critical_events:
                    # EVENT-AWARE CMI (guideline): a small feature change must never hide an important event.  Always kept:
                    #  link_failure    hop failed after all MAC attempts (= packet drop)
                    #  route_failure   the chosen next hop is a dead end (no route / TTL) -> the packet is lost further on
                    #  congestion      next hop queue > 80 %
                    #  neighbour_loss  a forwarding candidate disappeared
                    kinds = []
                    if not delivered:
                        kinds.append("link_failure")
                    if getattr(env, "_last_route_failure", False):
                        kinds.append("route_failure")
                    if bool(step_data.congested_per_slot[action]):
                        kinds.append("congestion")
                    if bool(step_data.critical):
                        kinds.append("neighbour_loss")
                    crit = bool(kinds)
                    if crit:
                        n_critical_events += 1
                        for k_ in kinds:
                            crit_kind[k_] += 1
                        if critical_keep_prob < 1.0 and crit_rng.random() >= critical_keep_prob:
                            crit = False
                    if crit and not stage1_keep:
                        n_kept_by_critical += 1
                    stage1_keep = stage1_keep or crit
                a["ops_flt"] += OPS_CMI
                cmi_scores_run.append(cmi_score)
                cmi_times.append(cmi_s)
                a["cmi_t"].append(cmi_s)
            else:
                stage1_keep = True

            td_s = 0.0
            rb = rec_bytes(step_data)
            total_rec_bytes_all += rb
            if stage1_keep:
                n_stage1_kept_total += 1
                a["kept"] += 1
                node_stats[node_id]["n_cmi_kept"] += 1
                if not client_scheme:      # client schemes keep experience local: nothing is sent
                    node_stats[ch]["ch_records_received"] += 1
                    ce = ch_ep.setdefault(ch, dict(received=0, train_steps=0, train_ms=0.0))
                    ce["received"] += 1
                    ch_received_cum[ch] = ch_received_cum.get(ch, 0) + 1
                    # --- communication overhead of this candidate record (MN -> CH) ---
                    a["exp_bytes"] += rb
                    a["exp_pkts"] += 1
                if (not client_scheme) and node_id != ch:
                    d = dist(env.positions[node_id], env.positions[ch])
                    _etx, _erx = _tx_energy_j(rb, d), _rx_energy_j(rb)
                    a["comm_e"] += _etx + _erx
                    a["e_rec"] += _etx + _erx
                    if charge:
                        charge(node_id, _etx)
                        charge(ch, _erx)
                # --- Stage 2 prep at CH: TD error from CH's own learning weights ---
                t2 = time.perf_counter()
                local_model_ch, _, buf_ch, _ = get_ch_state(lrn)
                with torch.no_grad():
                    x_a = step_data.cand_feats[action]
                    pred_q = local_model_ch(x_a).item()
                    nm = step_data.next_cand_mask
                    if double_dqn:
                        bootstrap = float(masked_double_q_batch(local_model_ch(step_data.next_cand_feats).unsqueeze(0),
                                                                target_models[lrn](step_data.next_cand_feats).unsqueeze(0),
                                                                nm.unsqueeze(0))[0])
                    else:
                        nq = (target_models[lrn] if use_tgt else local_model_ch)(step_data.next_cand_feats)
                        bootstrap = masked_max_q(nq, nm)          # Q-routing: value of the next hop's best neighbour (0 if terminal)
                target = reward + gamma * bootstrap
                td_error = abs(target - pred_q)
                buf_ch.append((x_a.clone(), action, (reward, step_data.next_cand_feats, nm), td_error, node_id, _next_exp_id[0]))
                a["ops_trn"] += OPS_INFER * (1 + int(nm.sum().item()))
                if double_dqn:
                    a["ops_trn"] += OPS_INFER * int(nm.sum().item())          # extra online-network pass
                _next_exp_id[0] += 1
                td_s = time.perf_counter() - t2
            else:
                node_stats[node_id]["n_cmi_discarded"] += 1

            # ---------- Stage 2 + local training at this event's CH ----------
            train_s = sel_s = upd_s = 0.0
            local_model_ch, opt_ch, buf, _ = get_ch_state(lrn)
            may_train = len(buf) >= batch_size and (train_trigger == "every_event" or stage1_keep)
            if may_train:
                t_train0 = time.perf_counter()
                n_buf = len(buf)
                idxs, is_w = None, None
                if replay_mode == "td_topk":          # proposed: top-kappa by STORED |TD|, uniform within
                    ranked = sorted(buf, key=lambda x: abs(x[3]), reverse=True)
                    n_keep = max(batch_size, int(len(ranked) * keep_fraction))
                    batch = random.sample(ranked[:n_keep], min(batch_size, n_keep))
                elif replay_mode == "per":            # reference: proportional PER + IS weights + priority refresh
                    pr = (np.array([abs(x[3]) for x in buf], dtype=np.float64) + 1e-3) ** per_alpha
                    probs = pr / pr.sum()
                    idxs = np.random.choice(n_buf, size=min(batch_size, n_buf), replace=False, p=probs)
                    batch = [buf[k] for k in idxs]
                    w = (n_buf * probs[idxs]) ** (-per_beta)
                    is_w = torch.tensor(w / w.max(), dtype=torch.float32)
                else:                                  # uniform replay
                    batch = random.sample(buf, min(batch_size, n_buf))
                sel_s = time.perf_counter() - t_train0
                t_upd0 = time.perf_counter()
                for _, _, _, _, nid, exp_id in batch:
                    node_stats[nid]["n_td_kept"] += 1
                    node_unique_used_exp_ids[nid].add(exp_id)
                X = torch.stack([b[0] for b in batch])
                R = torch.tensor([b[2][0] for b in batch], dtype=torch.float32)
                NF = torch.stack([b[2][1] for b in batch])
                NM = torch.stack([b[2][2] for b in batch])
                with torch.no_grad():                     # Bellman target from the (periodically synced) TARGET network
                    if double_dqn:
                        targets = R + gamma * masked_double_q_batch(local_model_ch(NF), target_models[lrn](NF), NM)
                    else:
                        nq = (target_models[lrn] if use_tgt else local_model_ch)(NF)
                        targets = R + gamma * masked_max_q_batch(nq, NM)
                preds = local_model_ch(X)
                loss = loss_fn(preds, targets) if is_w is None else (is_w * (preds - targets) ** 2).mean()
                opt_ch.zero_grad()
                loss.backward()
                if fedada:      # gradient statistics for the adaptive aggregation schedule (smoothness L, gradient energy sigma^2)
                    _g = torch.cat([q_.grad.flatten() for q_ in local_model_ch.parameters()]).detach().clone()
                    _w = torch.cat([q_.data.flatten() for q_ in local_model_ch.parameters()]).clone()
                    _st = gstat.setdefault(lrn, {})
                    sig2_acc.append(float((_g ** 2).sum()))
                    if "g" in _st:
                        _dw = float((_w - _st["w"]).norm())
                        if _dw > 1e-9:
                            L_acc.append(float((_g - _st["g"]).norm()) / _dw)
                    _st["g"], _st["w"] = _g, _w
                opt_ch.step()
                if use_tgt:
                    train_count[lrn] = train_count.get(lrn, 0) + 1
                    if train_count[lrn] % target_sync == 0:
                        target_models[lrn].load_state_dict(local_model_ch.state_dict())
                if replay_mode == "per":
                    for k, ntd in zip(idxs, (targets - preds.detach()).abs().tolist()):
                        e = buf[k]
                        buf[k] = (e[0], e[1], e[2], ntd, e[4], e[5])
                if len(buf) > 2000:
                    local_buffers[lrn] = buf[-2000:]
                upd_s = time.perf_counter() - t_upd0
                train_s = sel_s + upd_s
                a["ops_trn"] += 3 * OPS_INFER * len(batch) * 2        # forward + backward + target pass per sample
                if double_dqn:
                    a["ops_trn"] += OPS_INFER * int(NM.sum().item())  # extra online-network pass over the next-hop candidates
                training_times.append(train_s)
                total_train_steps += 1
                a["train_steps"] += 1
                a["train_ms"] += train_s * 1000
                ce = ch_ep.setdefault(lrn, dict(received=0, train_steps=0, train_ms=0.0))
                ce["train_steps"] += 1
                ce["train_ms"] += train_s * 1000
                ch_train_cum[lrn] = ch_train_cum.get(lrn, 0) + 1
                node_stats[lrn]["ch_train_steps"] += 1
                log.log_scalar("training", step=n_events_total, name="loss", value=loss.item(),
                                episode=ep, cluster_head=ch)
            elif len(buf) > 2000:
                local_buffers[lrn] = buf[-2000:]

            # ---------- forward <- learn weight refresh (async copy swap + CH -> member delivery, adaptive) ----------
            sync_s = 0.0
            if pipeline_mode == "async":
                ch_event_counters[lrn] = ch_event_counters.get(lrn, 0) + 1
                if ch_event_counters[lrn] >= async_round_len:
                    t3 = time.perf_counter()
                    ch_event_counters[lrn] = 0
                    sd_now = local_model_ch.state_dict()
                    if maybe_deliver(lrn, a, sd_now):
                        get_ch_state(lrn)[3].load_state_dict(sd_now)
                    sync_s = time.perf_counter() - t3
            elif count_fwd_delivery and not client_scheme and use_sdn:
                ch_event_counters[lrn] = ch_event_counters.get(lrn, 0) + 1     # sync: members still hold a copy refreshed at the same cadence
                if ch_event_counters[lrn] >= async_round_len:
                    ch_event_counters[lrn] = 0
                    maybe_deliver(lrn, a, local_model_ch.state_dict())

            # ---------- client schemes: event-driven model aggregation (HierFAVG / FedAvg-cloud) ----------
            if client_scheme and train_s > 0:
                if learning_scheme == "hierfavg":
                    edge_updates[ch] = edge_updates.get(ch, 0) + 1
                    mem = members_of.get(ch, [node_id])
                    if edge_updates[ch] >= kap1 * len(mem):                       # ~kappa1 updates per client
                        st = [get_ch_state(m)[0].state_dict() for m in mem]
                        cnt = [max(1, len(local_buffers[m])) for m in mem]
                        merged = fedavg(st, cnt)
                        if server_lr != 1.0:
                            merged = _server_step(edge_model.get(ch, global_model.state_dict()), merged, server_lr)
                        for m in mem:
                            load_into(m, merged)
                        e_agg = 0.0
                        ups = [m for m in mem if m != ch]
                        for m in ups:
                            e_agg += model_unicast(m, ch)
                        e_agg += model_broadcast(ch, ups)
                        nb = len(ups)
                        a["mu"] += nb * MODEL_BYTES_FP32; a["mu_p"] += nb
                        a["md"] += MODEL_BYTES_FP32 if ups else 0; a["md_p"] += 1 if ups else 0
                        a["comm_e"] += e_agg
                        a["e_fl"] += e_agg
                        edge_model[ch], edge_samples[ch] = merged, sum(cnt)
                        edge_rounds[ch] = edge_rounds.get(ch, 0) + 1
                        edge_updates[ch] = 0
                        agg["edge_rounds"] += 1
                        # FedAda-style schedule: re-derive (p, q) from the smoothed gradient statistics measured since the last edge round
                        if fedada and sig2_acc and L_acc:
                            _s2, _L = float(np.mean(sig2_acc)), float(np.mean(L_acc))
                            sig2_acc.clear(); L_acc.clear()
                            fa_ema[0] = _s2 if fa_ema[0] is None else 0.7 * fa_ema[0] + 0.3 * _s2
                            fa_ema[1] = _L if fa_ema[1] is None else 0.7 * fa_ema[1] + 0.3 * _L
                            _cur = max(fa_ema[0] * fa_ema[1], 1e-12)
                            if fedada_ref[0] is None:
                                fedada_ref[0] = _cur
                            kap1 = int(min(max(int(round(int(kappa1) * (fedada_ref[0] / _cur) ** 0.5)), fedada_pmin), fedada_pmax))
                            kap2 = int(max(1, min(kap1 - 1, round(fedada_u * kap1))))
                        kappa_trace.append((agg["edge_rounds"], kap1, kap2))
                        if cloud_trigger == "pooled":
                            _have = [c for c in members_of if c in edge_model]
                            _fire = bool(_have) and sum(edge_rounds.get(c, 0) for c in _have) >= kap2 * len(members_of)
                        else:
                            _fire = all(edge_rounds.get(c, 0) >= kap2 and c in edge_model for c in members_of)
                        if _fire:
                            chs = list(members_of)                              # every current head receives the global model
                            up = [c for c in chs if c in edge_model]            # heads that have trained an edge model upload it
                            gm = fedavg([edge_model[c] for c in up], [edge_samples[c] for c in up])
                            if server_lr != 1.0:
                                gm = _server_step(global_model.state_dict(), gm, server_lr)
                            global_model.load_state_dict(gm)
                            e_c = 0.0
                            for c in up:
                                e_c += model_unicast(c, "gw")
                            e_c += model_broadcast("gw", chs)
                            for c in chs:
                                oth = [m for m in members_of[c] if m != c]
                                e_c += model_broadcast(c, oth)
                                a["md"] += MODEL_BYTES_FP32 if oth else 0; a["md_p"] += 1 if oth else 0
                            for n_ in range(n_nodes):
                                load_into(n_, gm)
                            a["mu"] += len(up) * MODEL_BYTES_FP32; a["mu_p"] += len(up)
                            a["md"] += MODEL_BYTES_FP32; a["md_p"] += 1
                            a["comm_e"] += e_c
                            a["e_fl"] += e_c
                            for c in chs:
                                edge_rounds[c] = 0
                            agg["cloud_rounds"] += 1
                            fedavg_rounds_done += 1
                            log.log_row("fedavg_rounds", {"episode": ep, "round": fedavg_rounds_done, "level": "cloud",
                                                          "n_cluster_heads": len(chs), "model_up_bytes": 0, "model_down_bytes": 0,
                                                          "kappa1": kap1, "kappa2": kap2})
                else:                                                                # fedavg_cloud
                    cloud_updates[0] += 1
                    if cloud_updates[0] >= kappa1 * kappa2 * n_nodes:
                        allm = list(range(n_nodes))
                        gm = fedavg([get_ch_state(m)[0].state_dict() for m in allm],
                                    [max(1, len(local_buffers[m])) for m in allm])
                        global_model.load_state_dict(gm)
                        e_c = 0.0
                        for m in allm:
                            load_into(m, gm)
                            e_c += model_unicast(m, "gw")
                        e_c += model_broadcast("gw", allm)
                        a["mu"] += n_nodes * MODEL_BYTES_FP32; a["mu_p"] += n_nodes
                        a["md"] += MODEL_BYTES_FP32; a["md_p"] += 1
                        a["comm_e"] += e_c
                        a["e_fl"] += e_c
                        cloud_updates[0] = 0
                        agg["cloud_rounds"] += 1
                        fedavg_rounds_done += 1
                        log.log_row("fedavg_rounds", {"episode": ep, "round": fedavg_rounds_done, "level": "cloud",
                                                      "n_cluster_heads": 0, "model_up_bytes": 0, "model_down_bytes": 0})

            # ---------- FAIR latency measures (identical definition in EVERY mode) ----------
            # infer   : T_sel - T_arr           (next-hop inference only)
            # event   : infer + CMI + TD prep + training + weight swap
            #           (ALL node-side work this event causes, same in async & sync)
            # forward : time until the packet can leave the node:
            #           async -> infer (the rest is deferred to the learning plane)
            #           sync  -> event (training blocks forwarding)
            event_s = infer_s + cmi_s + td_s + train_s + sync_s
            fwd_s = infer_s if pipeline_mode == "async" else event_s
            lat_infer.append(infer_s); lat_event.append(event_s); lat_fwd.append(fwd_s)
            tm["cmi"].append(cmi_s); tm["td"].append(td_s); tm["sel"].append(sel_s)
            tm["upd"].append(upd_s); tm["sync"].append(sync_s)
            a["infer"].append(infer_s); a["event"].append(event_s); a["fwd"].append(fwd_s)

            event_rows.append({
                "episode": ep, "event_id": n_events_total, "node_id": node_id,
                "cluster_head": ch, "action": action, "reward": round(reward, 4),
                "stage1_kept": stage1_keep,
                "cmi_score": round(cmi_score, 6) if use_cmi else "",
                "cmi_time_us": round(cmi_s * 1e6, 3), "td_prep_us": round(td_s * 1e6, 3),
                "select_us": round(sel_s * 1e6, 3), "update_us": round(upd_s * 1e6, 3),
                "sync_us": round(sync_s * 1e6, 3),
                "delivered": int(delivered), "delay_ms": round(delay_ms, 3),
                "infer_us": round(infer_s * 1e6, 3), "event_us": round(event_s * 1e6, 3),
                "forward_us": round(fwd_s * 1e6, 3), "trained": int(train_s > 0),
            })

        # =================== end of episode ===================
        log.log_rows("routing_events", event_rows)
        episode_rewards.append(ep_reward / steps_per_episode)
        pdr_ep = a["delivered"] / max(1, a["events"])
        episode_pdrs.append(pdr_ep)

        fracs = np.array([env.nodes[i].energy_j / env.nodes[i].energy_max_j for i in range(n_nodes)])
        n_alive = int((fracs > 0.001).sum())
        if first_dead_ep is None and n_alive < n_nodes:
            first_dead_ep = ep
        consumed_j = float(sum(init_energy) - sum(env.nodes[i].energy_j for i in range(n_nodes)))

        current_chs_for_log = sorted(sdn.cluster_heads) if sdn is not None else cluster_heads
        active_set = set(current_chs_for_log)
        # per-CH workload + replay-buffer occupancy (episode end)
        ch_rows = []
        for chid in sorted(set(ch_ep) | active_set):
            ce = ch_ep.get(chid, dict(received=0, train_steps=0, train_ms=0.0))
            occ = len(local_buffers.get(chid, []))
            if chid in active_set:
                ch_buf_occ_samples.append(occ)
            ch_rows.append({"episode": ep, "cluster_head": chid,
                            "is_active_ch": chid in active_set,
                            "records_received": ce["received"], "train_steps": ce["train_steps"],
                            "train_time_ms": round(ce["train_ms"], 4),
                            "buffer_occupancy": occ, "buffer_capacity": 2000,
                            "buffer_fill_pct": round(100.0 * occ / 2000, 2)})
        log.log_rows("ch_workload", ch_rows)
        active_occ = [r["buffer_occupancy"] for r in ch_rows if r["is_active_ch"]]

        pct_ret_running = 100 * n_stage1_kept_total / max(1, n_events_total)
        total_exp_tx_bytes += a["exp_bytes"]; total_exp_tx_pkts += a["exp_pkts"]
        total_comm_energy_j += a["comm_e"]

        # ---- SDN Server: hierarchical FedAvg round (+ its communication cost) ----
        model_up_b = model_down_b = 0
        if client_scheme:
            model_up_b, model_down_b = a["mu"], a["md"]
            total_model_up_bytes += a["mu"]; total_model_up_pkts += a["mu_p"]
            total_model_down_bytes += a["md"]; total_model_down_pkts += a["md_p"]
        if (not client_scheme) and local_models:
            current_ch_set = set(sdn.cluster_heads) if sdn is not None else {0}
            active_chs = [c for c in local_models.keys() if c in current_ch_set]
            part = []                                        # CHs that take part in this aggregation round
            if active_chs:
                if fl_mode == "periodic":
                    if (ep + 1) % fedavg_round_episodes == 0:
                        part = list(active_chs)
                else:
                    # ADAPTIVE FL: a round happens only when enough USEFUL updates exist.  A CH is ready when it has trained
                    # >= fl_min_updates steps since its last upload AND its model moved >= fl_drift_thr from the global model.
                    n_fl_checks += 1
                    gap = ep - last_round_ep
                    gflat = global_model.state_dict()
                    ready = [c for c in active_chs
                             if ch_train_cum.get(c, 0) - steps_at_upload.get(c, 0) >= fl_min_updates
                             and _rel_drift(local_models[c].state_dict(), gflat) >= fl_drift_thr]
                    if gap >= fl_min_gap_episodes and ready and len(ready) >= min(fl_min_chs, len(active_chs)):
                        part = ready
                    elif gap >= fl_max_gap_episodes:                     # safety net: never stay silent forever
                        part = [c for c in active_chs if ch_train_cum.get(c, 0) - steps_at_upload.get(c, 0) > 0]
                    if not part:
                        n_fl_rounds_skipped += 1
            if part:
                state_dicts = [local_models[c].state_dict() for c in part]
                sample_counts = [max(1, len(local_buffers[c])) for c in part]
                merged = fedavg(state_dicts, sample_counts)
                global_model.load_state_dict(merged)
                for c in part:
                    load_into(c, merged)
                    steps_at_upload[c] = ch_train_cum.get(c, 0)
                    _cb = a["comm_e"]
                    if pipeline_mode == "async":
                        if maybe_deliver(c, a, merged):          # the refreshed global weights reach the members only if they changed enough
                            forward_models[c].load_state_dict(merged)
                    else:
                        maybe_deliver(c, a, merged)
                    total_comm_energy_j += a["comm_e"] - _cb
                last_round_ep = ep
                fedavg_rounds_done += 1
                K = len(part)
                model_up_b = K * MODEL_BYTES_FP32            # K unicast uploads CH -> SDN server
                model_down_b = MODEL_BYTES_FP32              # ONE broadcast SDN -> the participating CHs
                total_model_up_bytes += model_up_b; total_model_up_pkts += K
                total_model_down_bytes += model_down_b; total_model_down_pkts += 1
                far = max(dist(env.positions[c], gw_xy) for c in part)
                e_model = sum(_tx_energy_j(MODEL_BYTES_FP32, dist(env.positions[c], gw_xy))
                              + _rx_energy_j(MODEL_BYTES_FP32) for c in part)
                e_model += _tx_energy_j(MODEL_BYTES_FP32, far) + K * _rx_energy_j(MODEL_BYTES_FP32)
                total_comm_energy_j += e_model
                a["comm_e"] += e_model
                a["e_fl"] += e_model
                if charge:
                    for c in part:
                        charge(c, _tx_energy_j(MODEL_BYTES_FP32, dist(env.positions[c], gw_xy)) + _rx_energy_j(MODEL_BYTES_FP32))
                log.log_row("fedavg_rounds", {
                    "episode": ep, "round": fedavg_rounds_done, "n_cluster_heads": K, "n_active_cluster_heads": len(active_chs),
                    "sample_counts": str(sample_counts),
                    "model_up_bytes": model_up_b, "model_down_bytes": model_down_b})
        tot_e_rec += a["e_rec"]; tot_e_ctl += a["e_ctl"]; tot_e_fl += a["e_fl"]
        total_ops_inf += a["ops_inf"]; total_ops_trn += a["ops_trn"]; total_ops_flt += a["ops_flt"]
        ops_ep = a["ops_inf"] + a["ops_trn"] + a["ops_flt"]

        total_comm_bytes_ep = a["exp_bytes"] + model_up_b + model_down_b + a["ctrl_bytes"] + a.get("fw", 0)
        row = {
            "episode": ep, "epsilon": round(current_epsilon, 4),
            "mean_reward": round(episode_rewards[-1], 5),
            "pdr": round(pdr_ep, 5),
            "e2e_delay_ms": round(float(np.mean(a["delay_deliv"])), 4) if a["delay_deliv"] else 0.0,
            "delay_all_ms": round(float(np.mean(a["delay_all"])), 4),
            "events_generated": a["events"], "events_retained": a["kept"],
            "retention_pct_ep": round(100.0 * a["kept"] / max(1, a["events"]), 3),
            "retention_pct_running": round(pct_ret_running, 3),
            "exp_tx_packets": a["exp_pkts"], "exp_tx_bytes": a["exp_bytes"],
            "bytes_if_unfiltered": int(a["events"] * total_rec_bytes_all / max(1, n_events_total)),
            "fwd_delivery_bytes": a.get("fw", 0),
            "model_up_bytes": model_up_b, "model_down_bytes": model_down_b,
            "total_comm_bytes": total_comm_bytes_ep,
            "comm_energy_est_j": round(a["comm_e"], 6),
            "train_steps": a["train_steps"], "train_time_ms": round(a["train_ms"], 3),
            "infer_latency_ms": _stat(a["infer"], np.mean, 1000),
            "event_latency_ms": _stat(a["event"], np.mean, 1000),
            "forward_latency_ms": _stat(a["fwd"], np.mean, 1000),
            "cmi_time_us": _stat(a["cmi_t"], np.mean, 1e6, 3),
            "mean_energy_frac": round(float(fracs.mean()), 5),
            "min_energy_frac": round(float(fracs.min()), 5),
            "std_energy_frac": round(float(fracs.std()), 5),
            "energy_consumed_j": round(consumed_j, 2), "n_alive_nodes": n_alive,
            "n_cluster_heads": len(current_chs_for_log),
            "ch_buffer_occ_mean": round(float(np.mean(active_occ)), 2) if active_occ else 0.0,
            "ch_buffer_occ_max": int(max(active_occ)) if active_occ else 0,
            "fedavg_round_done": int(model_up_b > 0),
            "control_bytes": a["ctrl_bytes"], "control_packets": a["ctrl_pkts"],
            "ch_energy_mean_frac": round(ch_e_now, 5), "ch_cpu_mean": round(ch_c_now, 5),
            "n_eligible_ch": n_elig_now, "compute_energy_est_j": round(ops_ep * E_OP_J, 9),
        }
        if hasattr(env, "pop_episode_packet_stats"):
            row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in env.pop_episode_packet_stats().items()})
        ep_rows.append(row)
        log.log_row("episode_metrics", row)
        # long-format per-episode table
        log.log_scalar("episode_reward", step=ep, name="mean_reward", value=episode_rewards[-1])
        log.log_scalar("episode_reward", step=ep, name="epsilon_used", value=current_epsilon)
        log.log_scalar("episode_reward", step=ep, name="pct_retained_running", value=pct_ret_running)
        log.log_scalar("episode_reward", step=ep, name="decision_latency_ms_rolling",
                        value=row["forward_latency_ms"])
        log.log_row("cluster_snapshot", {
            "episode": ep, "n_cluster_heads": len(current_chs_for_log),
            "cluster_heads": ",".join(map(str, current_chs_for_log)),
            "member_of": (",".join(f"{i}:{sdn.member_of.get(i, -1)}" for i in range(n_nodes))
                          if sdn is not None else ""),
        })

        if live_callback is not None:
            try:
                live_callback(dict(
                    episode=ep, episodes=episodes, mean_reward=episode_rewards[-1],
                    pct_retained=pct_ret_running, fedavg_rounds=fedavg_rounds_done,
                    decision_latency_ms=row["forward_latency_ms"],
                    ep_row=row, ep_rows=ep_rows, ch_rows=ch_rows,
                    cmi_scores=cmi_scores_run, cmi_threshold=threshold, use_cmi=use_cmi,
                    cluster_heads=current_chs_for_log, sdn=sdn, node_stats=node_stats,
                    positions=env.positions, n_nodes=n_nodes,
                ))
            except Exception as e:
                print(f"WARNING: live dashboard update failed at episode {ep} ({e}). "
                      f"Continuing - this only affects the live view/video, not your results.")

    # ================= run summary =================
    pipeline_wall_time = time.time() - pipeline_start
    target_r = 0.9 * float(np.mean(episode_rewards[-5:]))
    convergence_episode = episodes - 1
    for i in range(len(episode_rewards) - 4):
        if float(np.mean(episode_rewards[i:i + 5])) >= target_r:
            convergence_episode = i
            break

    pct_stage1 = 100.0 * n_stage1_kept_total / max(1, n_events_total)
    final_cluster_heads = sorted(sdn.cluster_heads) if sdn is not None else cluster_heads
    fin = np.array([env.nodes[i].energy_j / env.nodes[i].energy_max_j for i in range(n_nodes)])
    drain = np.array([(init_energy[i] - env.nodes[i].energy_j) / max(1, episodes) for i in range(n_nodes)])
    pos = drain > 0
    proj_life = (float(np.min(np.array([env.nodes[i].energy_j for i in range(n_nodes)])[pos] / drain[pos]))
                 + episodes) if pos.any() else float("inf")
    ch_recv = np.array(list(ch_received_cum.values()), dtype=float)
    unfiltered_bytes = total_rec_bytes_all
    total_comm_bytes = (total_exp_tx_bytes + total_model_up_bytes + total_model_down_bytes + total_ctrl_bytes
                        + total_fwd_bytes)
    us = lambda arr: _stat(arr, np.mean, 1e6, 3)
    conv_p = len(episode_pdrs) - 1
    _tp = 0.9 * float(np.mean(episode_pdrs[-5:]))
    for _i in range(len(episode_pdrs) - 4):
        if float(np.mean(episode_pdrs[_i:_i + 5])) >= _tp:
            conv_p = _i
            break
    ms = lambda arr, fn: _stat(arr, fn, 1000)

    summary = dict(
        n_nodes=n_nodes, traffic_load=traffic_load, threshold=threshold,
        keep_fraction=keep_fraction, seed=seed, use_sdn=use_sdn, sdn_mode=sdn_mode,
        use_cmi=use_cmi, use_td_error=use_td_error, pipeline_mode=pipeline_mode,
        train_trigger=train_trigger,
        n_cluster_heads=len(final_cluster_heads), fedavg_rounds_done=fedavg_rounds_done,
        final_reward=episode_rewards[-1],
        mean_reward_last10=float(np.mean(episode_rewards[-10:])),
        convergence_episode=convergence_episode,
        # --- retention / records ---
        learning_scheme=learning_scheme, kappa1=kappa1, kappa2=kappa2, kappa1_final=kap1, kappa2_final=kap2,
        kappa1_mean=float(np.mean([k[1] for k in kappa_trace])) if kappa_trace else float(kappa1),
        n_hidden=n_hidden, double_dqn=bool(double_dqn), server_lr=float(server_lr), fedada=bool(fedada),
        edge_agg_rounds=agg['edge_rounds'], cloud_agg_rounds=agg['cloud_rounds'],
        n_events_total=n_events_total, n_stage1_kept=n_stage1_kept_total,
        pct_stage1_retained=round(pct_stage1, 2),
        pct_stage1_discarded=round(100.0 - pct_stage1, 2),
        # --- PDR / delay ---
        pdr_overall=round(n_delivered_total / max(1, n_events_total), 5),
        pdr_last10=round(float(np.mean(episode_pdrs[-10:])), 5),
        e2e_delay_mean_ms=_stat(e2e_delays, np.mean, 1, 4),
        e2e_delay_p95_ms=_stat(e2e_delays, lambda x: np.percentile(x, 95), 1, 4),
        delay_all_mean_ms=_stat(all_delays, np.mean, 1, 4),
        # --- communication overhead (actual logged bytes / packets) ---
        exp_tx_packets=total_exp_tx_pkts, exp_tx_bytes=total_exp_tx_bytes,
        model_up_packets=total_model_up_pkts, model_up_bytes=total_model_up_bytes,
        model_down_packets=total_model_down_pkts, model_down_bytes=total_model_down_bytes,
        total_comm_packets=total_exp_tx_pkts + total_model_up_pkts + total_model_down_pkts + total_ctrl_pkts,
        control_bytes=total_ctrl_bytes, control_packets=total_ctrl_pkts,
        replay_mode=replay_mode, ch_selection=ch_selection, max_chs=max_chs if max_chs else -1,
        reward_std_last10=float(np.std(episode_rewards[-10:])),
        pdr_convergence_episode=conv_p,
        ch_energy_mean_frac=round(float(np.nanmean(ch_energy_eps)), 5),
        ch_cpu_mean=round(float(np.nanmean(ch_cpu_eps)), 5) if not np.all(np.isnan(ch_cpu_eps)) else float("nan"),
        n_eligible_ch_mean=round(float(np.mean(elig_eps)), 2),
        compute_energy_est_j=round((total_ops_inf + total_ops_trn + total_ops_flt) * E_OP_J, 9),
        total_overhead_energy_est_j=round(total_comm_energy_j + (total_ops_inf + total_ops_trn + total_ops_flt) * E_OP_J, 6),
        # --- forwarding-path timing breakdown (per-event mean over ALL events, us) ---
        t_infer_us=us(lat_infer), t_cmi_us=us(tm['cmi']), t_td_prep_us=us(tm['td']),
        t_select_us=us(tm['sel']), t_update_us=us(tm['upd']), t_sync_us=us(tm['sync']),
        t_total_event_us=us(lat_event), t_forward_path_us=us(lat_fwd),
        total_comm_bytes=total_comm_bytes,
        bytes_if_unfiltered=unfiltered_bytes,
        bytes_saved_est=max(0, unfiltered_bytes - total_exp_tx_bytes),
        comm_reduction_pct_vs_unfiltered=round(
            100.0 * (1 - total_exp_tx_bytes / max(1, unfiltered_bytes)), 3),
        comm_energy_est_j=round(total_comm_energy_j, 6),
        # --- CH training workload ---
        total_train_steps=total_train_steps,
        train_steps_per_event=round(total_train_steps / max(1, n_events_total), 4),
        train_time_total_ms=round(float(np.sum(training_times)) * 1000, 3) if training_times else 0.0,
        training_time_mean_ms=ms(training_times, np.mean),
        ch_records_received_mean=round(float(ch_recv.mean()), 2) if len(ch_recv) else 0.0,
        ch_records_received_max=int(ch_recv.max()) if len(ch_recv) else 0,
        ch_records_received_cv=round(float(ch_recv.std() / ch_recv.mean()), 4)
                                if len(ch_recv) and ch_recv.mean() > 0 else 0.0,
        ch_buffer_occ_mean=round(float(np.mean(ch_buf_occ_samples)), 2) if ch_buf_occ_samples else 0.0,
        ch_buffer_occ_max=int(max(ch_buf_occ_samples)) if ch_buf_occ_samples else 0,
        # --- latency (FAIR: identical definitions in every mode) ---
        infer_latency_mean_ms=ms(lat_infer, np.mean), infer_latency_p95_ms=ms(lat_infer, lambda x: np.percentile(x, 95)),
        event_latency_mean_ms=ms(lat_event, np.mean), event_latency_p95_ms=ms(lat_event, lambda x: np.percentile(x, 95)),
        forward_latency_mean_ms=ms(lat_fwd, np.mean), forward_latency_p95_ms=ms(lat_fwd, lambda x: np.percentile(x, 95)),
        forward_latency_p99_ms=ms(lat_fwd, lambda x: np.percentile(x, 99)),
        deferred_work_mean_ms=round(ms(lat_event, np.mean) - ms(lat_infer, np.mean), 5),
        # aliases of the forward-latency statistics
        decision_latency_mean_ms=ms(lat_fwd, np.mean),
        decision_latency_p95_ms=ms(lat_fwd, lambda x: np.percentile(x, 95)),
        decision_latency_max_ms=ms(lat_fwd, np.max),
        cmi_time_mean_us=_stat(cmi_times, np.mean, 1e6, 3),
        cmi_time_p95_us=_stat(cmi_times, lambda x: np.percentile(x, 95), 1e6, 3),
        pipeline_wall_time_sec=round(pipeline_wall_time, 3),
        # --- energy / lifetime ---
        energy_mean_frac_final=round(float(fin.mean()), 5),
        energy_min_frac_final=round(float(fin.min()), 5),
        energy_std_frac_final=round(float(fin.std()), 5),
        energy_jain_final=round(float(fin.sum() ** 2 / (len(fin) * np.sum(fin ** 2) + 1e-12)), 5),
        energy_total_consumed_j=round(float(sum(init_energy) - sum(env.nodes[i].energy_j for i in range(n_nodes))), 2),
        n_dead_nodes_final=int((fin <= 0.001).sum()),
        first_node_death_episode=-1 if first_dead_ep is None else first_dead_ep,
        projected_lifetime_episodes_first_node=round(proj_life, 1) if np.isfinite(proj_life) else -1,
    )
    if sdn is not None:
        summary.update({f"energy_{k}": v for k, v in env.energy_fairness_stats().items()})
    if hasattr(env, "packet_summary"):
        summary.update(env.packet_summary())
    # ---------------- v10 (guideline) accounting ----------------
    K_ch = len(final_cluster_heads)
    mean_valid = n_valid_sum / max(1, ops_decisions)
    rec_b_mean = total_rec_bytes_all / max(1, n_events_total)
    # ALL energy costs (guideline 4).  Radio items are deducted from the batteries inside the packet simulator; the MCU compute items are
    # MODELLED (ops x E_OP_J) and reported on top.  total_energy_all_j is the number to compare between methods.
    e_infer, e_train, e_filter = total_ops_inf * E_OP_J, total_ops_trn * E_OP_J, total_ops_flt * E_OP_J
    radio_total = summary.get("pkt_energy_total_j", 0.0)
    summary.update(
        model=f"shared {n_feat}-{n_hidden}-1 candidate DQN", model_params=MODEL_PARAMS, model_message_bytes=MODEL_BYTES_FP32,
        extra_feats=",".join(extra_feats), beacon_meta=",".join(beacon_meta),
        critical_events=critical_events, target_net=use_tgt, count_fwd_delivery=count_fwd_delivery,
        n_critical_events=n_critical_events, n_kept_by_critical=n_kept_by_critical,
        pct_kept_by_critical=round(100.0 * n_kept_by_critical / max(1, n_events_total), 3),
        n_critical_link_failure=crit_kind["link_failure"], n_critical_route_failure=crit_kind["route_failure"],
        n_critical_congestion=crit_kind["congestion"], n_critical_neighbour_loss=crit_kind["neighbour_loss"],
        # FL communication, split exactly as in the guideline: B_FL = B(member->CH) + B(CH->SDN) + B(SDN->nodes)
        fl_mode=fl_mode, n_fl_rounds=fedavg_rounds_done, n_fl_checks=n_fl_checks, n_fl_checks_skipped=n_fl_rounds_skipped,
        n_fwd_deliveries=n_deliveries, n_fwd_deliveries_skipped=n_deliveries_skipped,
        bytes_member_to_ch=total_exp_tx_bytes, bytes_ch_to_sdn=total_model_up_bytes,
        bytes_sdn_to_nodes=total_model_down_bytes + total_fwd_bytes,
        fwd_delivery_bytes=total_fwd_bytes, fwd_delivery_packets=total_fwd_pkts,
        fl_total_bytes=total_exp_tx_bytes + total_model_up_bytes + total_model_down_bytes + total_fwd_bytes,
        # everything on the radio that is NOT user data: learning (records+models+control) + routing beacons + SDN reports
        beacon_bytes=summary.get("pkt_beacon_bytes", 0), beacon_meta_bytes=summary.get("pkt_beacon_meta_bytes", 0),
        total_ctrl_all_bytes=total_comm_bytes + summary.get("pkt_beacon_bytes", 0) + summary.get("pkt_sdnctl_bytes", 0),
        total_comm_energy_all_j=round(total_comm_energy_j + summary.get("pkt_energy_beacon_j", 0.0)
                                      + summary.get("pkt_energy_sdnctl_j", 0.0), 6),
        # energy breakdown (J): data TX+RX | beacons | routing control (SDN reports / pushes / discovery) | SDN health+role control |
        #                       member->CH experiences | FL model upload + broadcast + weight delivery | DQN inference | DQN training | CMI filter
        energy_data_j=summary.get("pkt_energy_data_j", 0.0), energy_beacon_j=summary.get("pkt_energy_beacon_j", 0.0),
        energy_routing_ctrl_j=summary.get("pkt_energy_sdnctl_j", 0.0), energy_sdn_health_j=round(tot_e_ctl, 6),
        energy_member_to_ch_j=round(tot_e_rec, 6), energy_fl_models_j=round(tot_e_fl, 6),
        energy_inference_j=round(e_infer, 9), energy_training_j=round(e_train, 9), energy_filter_j=round(e_filter, 9),
        compute_energy_all_j=round(e_infer + e_train + e_filter, 9),
        total_energy_all_j=round(radio_total + e_infer + e_train + e_filter, 6),
        record_bytes_mean=round(rec_b_mean, 2),
        # MCU-side cost model (MODELLED, not measured on hardware - see docs): MACs per routing decision, memory
        mean_candidates=round(mean_valid, 3),
        inference_macs_per_decision=round(MODEL_PARAMS * mean_valid, 1),
        inference_energy_per_decision_uj=round(MODEL_PARAMS * mean_valid * E_OP_J * 1e6, 6),
        mn_ram_bytes=int(MODEL_PARAMS * 4 + 4 * n_feat * K_slots + 16 * K_slots),      # fp32 weights + feature rows + scores (members never train)
        ch_ram_bytes=int(2000 * (4 * n_feat + 8 + 4 * K_slots * n_feat + 4 * K_slots)
                         + 3 * MODEL_PARAMS * 4 + 8 * MODEL_PARAMS * 4),                # 2000-record replay + online/target/forward + Adam moments
    )

    per_node_rows = []
    for nid, stats in node_stats.items():
        stats["n_td_kept_unique"] = len(node_unique_used_exp_ids[nid])
        per_node_rows.append(dict(
            node_id=nid, ip_address=f"10.1.1.{nid + 1}",
            is_cluster_head=(nid in final_cluster_heads),
            retention_pct=round(100.0 * stats["n_cmi_kept"] / max(1, stats["n_events"]), 3),
            **stats))
    log.log_rows("per_node_stats", per_node_rows)

    if sdn is not None:
        for h in sdn.handover_log:
            log.log_row("handover_events", h)
        for f in sdn.fallback_log:
            log.log_row("fallback_events", f)
        summary["n_handover_events"] = len(sdn.handover_log)
        summary["n_fallback_events"] = len(sdn.fallback_log)

    run_dir = log.finish(summary)
    print(f"[{phase}] sdn={use_sdn}/{sdn_mode} cmi={use_cmi} td={use_td_error} "
          f"pipeline={pipeline_mode} seed={seed} -> reward={summary['final_reward']:.3f} "
          f"pdr={summary['pdr_overall']:.3f} retained={summary['pct_stage1_retained']}% "
          f"fwd_lat={summary['forward_latency_mean_ms']:.3f}ms -> {run_dir}")
    return summary, run_dir

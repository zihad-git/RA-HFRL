"""
RA-HFRL v10 sanity tests.   Run:  cd tests && python3 test_sanity.py      (about 2-4 minutes, CPU only, nothing is left behind)

What is checked (every test is a single claim of the method or of the accounting):
  model      6-16-1 shared candidate DQN (129 parameters), masking, warm start, Bellman target, model-message size
  features   fixed [0,1] normalisation, feature provenance (what travels in beacons and what is local)
  CMI        worked examples of the CMI formula, node-side threshold, CH-side TD-error ranking,
             EVENT-AWARE filtering: critical events are kept although CMI is below the threshold
  routing    loop-free forwarding (hop-gradient + path audit), reward not credited on a dead-end hop, determinism, area scaling
  energy     beacon bytes/energy, member->CH, FL (periodic vs ADAPTIVE), inference/training compute; the grand total adds up
  FL         adaptive aggregation sends less than periodic aggregation; byte breakdown adds up
  baselines  7 non-learning + 6 learning baselines (incl. HierFAVG of Liu et al.) run and report the same keys
  size study N = 30 / 60 / 120 / 240: only N, area, CH cap and events change; N = 60 is the main experiment; per-node metrics, tests at the same N
  literature the 3 paper baselines (Manogaran 2025 double-DQN FL, Suresh 2024 federated DRL, FedAda 2024 adaptive aggregation):
             double-DQN target, damped server step, adaptive schedule, pooled cloud trigger, registry + 'only these' command
  pipeline   every experiment registry entry is valid, dry-run works, the exporter writes tables / figures / figure data
  removal    the legacy 5-16-4 model and the synthetic / ns-3 back-ends are gone
"""
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("pytorch", "scripts"):
    sys.path.insert(0, str(ROOT / sub))

import tiny_dqn  # noqa: E402
from tiny_dqn import (CandidateDQN, GAMMA, epsilon_greedy_action, masked_action_select, masked_max_q_batch,  # noqa: E402
                      model_message_bytes, warm_start_candidate_dqn)
import cmi_filter  # noqa: E402
from cmi_filter import RoutingEvent, compute_cmi, normalize_cmi_features, stage1_cmi_filter, stage2_td_error_rank  # noqa: E402
from rewards import RewardWeights, compute_reward  # noqa: E402
import packet_env  # noqa: E402
from packet_env import BASELINES, PacketRoutingEnv, baseline_action, run_packet_baseline  # noqa: E402
from hierarchical_train import run_hierarchical_training, _server_step  # noqa: E402
from tiny_dqn import masked_double_q_batch  # noqa: E402
from fedavg import fedavg  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="rahfrl_tests_"))
SMALL = dict(n_nodes=30, traffic_load="medium", episodes=4, steps_per_episode=60)
_out = []


def run(tag, **kw):
    """short learned run; results go to a temporary folder that is deleted at the end"""
    cfg = {**SMALL, **kw}
    cfg.setdefault("seed", 0)
    s, _ = run_hierarchical_training(phase=f"t_{tag}", base_dir=str(TMP), **cfg)
    return s


def drive(env, n_steps, policy="etx_shortest", seed=0):
    rng = random.Random(seed)
    for _ in range(n_steps):
        st = env.step()
        env.apply_action(st, baseline_action(policy, env, st, rng))


def test(fn):
    def wrapped():
        t0 = time.time()
        try:
            fn()
            _out.append((fn.__name__, True, time.time() - t0, ""))
        except Exception:
            _out.append((fn.__name__, False, time.time() - t0, traceback.format_exc(limit=4)))
    wrapped.__name__ = fn.__name__
    return wrapped


# ============================================================================================ model
@test
def t01_candidate_dqn_is_6_16_1_with_129_parameters():
    m = CandidateDQN(6, 16)
    assert m.count_parameters() == 129, m.count_parameters()          # 6*16 + 16 + 16*1 + 1
    assert [tuple(p.shape) for p in m.parameters()] == [(16, 6), (16,), (1, 16), (1,)]
    assert m(torch.rand(4, 6)).shape == (4,)                           # any number of neighbours, one score each
    assert m(torch.rand(5, 4, 6)).shape == (5, 4)
    assert CandidateDQN(5).count_parameters() == 113                   # local-only feature set
    assert model_message_bytes(129) == 516                             # one FL model message, 4 B / parameter


@test
def t02_masking_never_selects_an_invalid_neighbour():
    q = torch.tensor([9.0, 1.0, 2.0, 3.0])
    mask = torch.tensor([0, 1, 0, 1])
    assert masked_action_select(q, mask) == 3
    rng = random.Random(0)
    picks = {epsilon_greedy_action(q, mask, 1.0, rng) for _ in range(200)}      # epsilon = 1: pure exploration
    assert picks <= {1, 3} and picks == {1, 3}, picks
    try:
        masked_action_select(q, torch.zeros(4))
        assert False, "isolated node must raise"
    except ValueError:
        pass


@test
def t03_bellman_target_masked_max_and_terminal():
    q = torch.tensor([[1.0, 5.0, 3.0], [2.0, 9.0, 1.0], [4.0, 4.0, 4.0]])
    mask = torch.tensor([[1, 0, 1], [0, 0, 0], [1, 1, 1]])
    mx = masked_max_q_batch(q, mask)
    assert mx.tolist() == [3.0, 0.0, 4.0], mx                     # invalid slot ignored; no valid candidate = terminal = 0
    r = torch.tensor([-0.1, 0.5, 0.0])
    target = r + GAMMA * mx
    assert abs(target[1].item() - 0.5) < 1e-6                     # terminal: target = reward only
    assert abs(target[0].item() - (-0.1 + GAMMA * 3.0)) < 1e-6


@test
def t04_warm_start_prefers_good_neighbours_and_is_deterministic():
    names = ("queue", "energy", "etx", "delay", "own_energy", "hop")
    torch.manual_seed(0)
    a = CandidateDQN(6)
    warm_start_candidate_dqn(a, names)
    torch.manual_seed(0)
    b = CandidateDQN(6)
    warm_start_candidate_dqn(b, names)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))     # same seed -> same start for every method
    good = torch.tensor([[0.1, 0.9, 0.1, 0.1, 0.5, 0.1]])      # empty queue, full battery, good link, near the sink
    bad = torch.tensor([[0.9, 0.2, 0.9, 0.8, 0.5, 0.9]])
    assert a(good).item() > a(bad).item()


@test
def t05_fedavg_is_weighted_by_samples():
    m1, m2 = CandidateDQN(6), CandidateDQN(6)
    for p in m1.parameters():
        p.data.fill_(0.0)
    for p in m2.parameters():
        p.data.fill_(1.0)
    g = fedavg([m1.state_dict(), m2.state_dict()], [100, 300])
    assert all(abs(v.mean().item() - 0.75) < 1e-6 for v in g.values())


# ============================================================================================ features
@test
def t06_candidate_features_are_fixed_range_and_named():
    env = PacketRoutingEnv(n_nodes=30, seed=1, extra_feats=("hop",), beacon_interval_s=0.5)
    assert list(env.feature_names) == ["queue", "energy", "etx", "delay", "own_energy", "hop"] and env.n_feats == 6
    rng = random.Random(0)
    lo, hi = 1.0, 0.0
    for _ in range(300):
        st = env.step()
        f = st.cand_feats[: int(st.valid_mask.sum())]
        lo, hi = min(lo, float(f.min())), max(hi, float(f.max()))
        env.apply_action(st, baseline_action("etx_shortest", env, st, rng))
    assert lo >= 0.0 and hi <= 1.0, (lo, hi)                         # FIXED physical normalisation, no running min/max
    for ex, n in [((), 5), (("rssi",), 6), (("hop", "rssi"), 7), (("pcost",), 6), (("hop", "cong"), 7)]:
        assert PacketRoutingEnv(n_nodes=30, seed=1, extra_feats=ex).n_feats == n


@test
def t07_neighbour_metadata_is_minimal_only_queue_and_energy_travel():
    def beacons(fields, interval=0.5):
        env = PacketRoutingEnv(n_nodes=30, seed=2, extra_feats=("hop",), beacon_interval_s=interval, beacon_fields=fields)
        drive(env, 400)
        return env
    e2, e0, e3 = beacons(("queue", "energy")), beacons(()), beacons(("queue", "energy", "delay"))
    assert e2.beacon_n > 50
    assert e2.beacon_bytes_base == e2.beacon_n * (packet_env.BEACON_HDR_B + packet_env.BEACON_BASE_B)   # existing header + payload: 14 B
    assert e2.beacon_bytes_meta == e2.beacon_n * 2                                                       # +1 B queue, +1 B energy
    assert e0.beacon_bytes_meta == 0                                                                     # existing beacon only
    assert e3.beacon_bytes_meta == e3.beacon_n * 3
    assert e0.e_beacon_meta_j == 0.0 and e2.e_beacon_meta_j > 0 and e3.e_beacon_meta_j > e2.e_beacon_meta_j / e2.beacon_n * e3.beacon_n
    # ETX_i, D_i, E_own are measured locally and H_i rides in the existing header: none of them may be a beacon field
    assert set(packet_env.BEACON_FIELD_B) == {"queue", "energy", "delay"}
    assert packet_env.BEACON_BASE_B == 4          # sink-tree cost / hop + parent are the EXISTING payload


@test
def t08_beacon_energy_is_charged_tx_at_farthest_and_rx_at_all_alive_neighbours():
    env = PacketRoutingEnv(n_nodes=30, seed=3, extra_feats=("hop",), beacon_interval_s=0.5)
    before = sum(n.energy_j for n in env.nodes)
    e, n_rx = env._bcast_energy(5, 20)
    after = sum(n.energy_j for n in env.nodes)
    d = max(1.0, max(env.dist(5, v) for v in env.nbrs[5]))
    n_rx_alive = len([v for v in env.nbrs[5] if v != env.gw and env.alive[v]])
    expect = packet_env.tx_energy_j(160, d) + n_rx_alive * packet_env.rx_energy_j(160)
    assert n_rx == n_rx_alive and abs(e - expect) < 1e-12
    assert abs((before - after) - expect) < 1e-9                     # and it really came out of the batteries
    ev = PacketRoutingEnv(n_nodes=30, seed=3, extra_feats=("hop",), beacon_interval_s=0.5, beacon_trigger=True, beacon_trigger_thr=0.05)
    drive(ev, 300)
    assert ev.beacon_trig_n > 0                                      # event-triggered beacons exist and are counted


# ============================================================================================ CMI / critical events
@test
def t09_cmi_worked_examples_and_threshold():
    n0 = normalize_cmi_features(buffer_occ=0.20, rssi_dbm=-60.0, delay_ms=40.0, energy_frac=0.80, etx=2.0)
    n1 = normalize_cmi_features(buffer_occ=0.21, rssi_dbm=-60.5, delay_ms=41.0, energy_frac=0.80, etx=2.0)
    calm = RoutingEvent(*(abs(n1[k] - n0[k]) for k in ("buffer", "rssi", "delay", "energy", "etx")))
    n2 = normalize_cmi_features(buffer_occ=0.90, rssi_dbm=-70.0, delay_ms=300.0, energy_frac=0.78, etx=4.0)
    busy = RoutingEvent(*(abs(n2[k] - n0[k]) for k in ("buffer", "rssi", "delay", "energy", "etx")))
    assert compute_cmi(calm) < 0.05 and compute_cmi(busy) > 0.15
    assert [e for e, _ in stage1_cmi_filter([calm, busy], threshold=0.15)] == [busy]
    d = RoutingEvent(0, 0, 0, 0, 0, deltas=(0.1, 0.2, 0.3))
    assert abs(compute_cmi(d) - 0.2) < 1e-9                           # candidate-feature CMI = mean of the |deltas|


@test
def t10_td_error_rank_keeps_the_most_surprising_half():
    exps = [("a", 0.1), ("b", 0.9), ("c", 0.5), ("d", 0.05)]
    kept = stage2_td_error_rank(exps, keep_fraction=0.5)
    names = [k[0] if isinstance(k, tuple) else k for k in kept]
    assert len(kept) == 2 and set(names) == {"b", "c"}, names


@test
def t11_critical_events_survive_a_cmi_threshold_that_discards_everything():
    # threshold 10 -> no event can pass the CMI gate; only critical events (link failure / route failure / congestion / neighbour loss) can
    on = run("crit_on", traffic_load="high", threshold=10.0, critical_events=True)
    off = run("crit_off", traffic_load="high", threshold=10.0, critical_events=False)
    assert on["n_critical_link_failure"] > 0                           # packet drops after the MAC retries happen at high load
    assert on["pct_stage1_retained"] > 5.0 and on["pct_kept_by_critical"] > 5.0, (on["pct_stage1_retained"], on["pct_kept_by_critical"])
    assert off["pct_stage1_retained"] == 0.0 and off["pct_kept_by_critical"] == 0.0
    for k in ("n_critical_link_failure", "n_critical_route_failure", "n_critical_congestion", "n_critical_neighbour_loss"):
        assert k in on
    assert on["n_critical_events"] == sum(on[k] for k in ("n_critical_link_failure", "n_critical_route_failure",
                                                         "n_critical_congestion", "n_critical_neighbour_loss"))
    # and the saved critical experiences are not free: they cost member->CH bytes and energy
    assert on["bytes_member_to_ch"] > off["bytes_member_to_ch"] and on["energy_member_to_ch_j"] > off["energy_member_to_ch_j"]


@test
def t12_cmi_filter_reduces_member_to_ch_traffic():
    with_cmi = run("cmi_on", threshold=0.05)
    no_cmi = run("cmi_off", use_cmi=False, critical_events=False)
    assert with_cmi["pct_stage1_retained"] < 100.0 and no_cmi["pct_stage1_retained"] == 100.0
    assert with_cmi["bytes_member_to_ch"] < no_cmi["bytes_member_to_ch"]


# ============================================================================================ routing correctness
@test
def t13_forwarding_is_loop_free_by_construction_and_audited():
    env = PacketRoutingEnv(n_nodes=60, seed=4, extra_feats=("hop",), beacon_interval_s=0.5)
    rng = random.Random(1)
    for _ in range(1500):                                                   # random actions = worst case for loops
        st = env.step()
        u = st.node_id
        n_valid = int(st.valid_mask.sum())
        cands = env._pending.cands[:n_valid]
        assert all(env.hops[v] < env.hops[u] for v in cands), "every candidate must be strictly closer to the gateway"
        env.apply_action(st, rng.randrange(n_valid))
    assert env.loop_events == 0 and env.packet_summary()["pkt_loop_events"] == 0
    assert all(len(set(pk["path"])) == len(pk["path"]) for pk in env.pkts.values())      # no node twice on any packet's path


@test
def t14_reward_is_not_credited_when_the_hop_leads_into_a_dead_end():
    env = PacketRoutingEnv(n_nodes=60, seed=5, extra_feats=("hop",), beacon_interval_s=0.5, max_cands=6)
    rng = random.Random(2)
    n_fail = n_ok = 0
    for _ in range(3000):
        st = env.step()
        env.apply_action(st, rng.randrange(int(st.valid_mask.sum())))
        if env._last_route_failure:
            n_fail += 1
            assert env.delivered_for_action(st, 0) is False
            assert env.reward_for_action(st, 0) <= compute_reward(False, 0.0, 0.0, False, env.reward_weights) + 1.0
        else:
            n_ok += 1
    assert n_ok > 0
    # reward function itself: success term only on success; continuous congestion replaces the binary flag when supplied
    w = RewardWeights(0.4, 0.3, 0.2, 0.1)
    assert compute_reward(True, 20, 0.0, False, w) > compute_reward(False, 20, 0.0, False, w)
    assert compute_reward(True, 20, 0.0, False, w, congestion_level=0.79) < compute_reward(True, 20, 0.0, False, w, congestion_level=0.1)
    try:
        RewardWeights(0.5, 0.5, 0.5, 0.5)
        assert False
    except AssertionError as e:
        assert "sum to 1" in str(e)


@test
def t15_simulation_is_deterministic_per_seed_and_seeds_differ():
    def one(seed):
        s = run("det", seed=seed, episodes=3)
        return s["pkt_pdr"], s["total_energy_all_j"], s["total_ctrl_all_bytes"]
    assert one(7) == one(7)
    assert one(7) != one(8)


@test
def t16_area_size_keeps_density_for_the_network_size_study():
    small, big = PacketRoutingEnv(n_nodes=60, seed=0), PacketRoutingEnv(n_nodes=240, seed=0, area_size=800.0)
    assert max(max(p) for p in small.positions.values()) <= packet_env.AREA
    assert max(max(p) for p in big.positions.values()) > packet_env.AREA and max(max(p) for p in big.positions.values()) <= 800.0
    assert big.gw_xy == (400.0, 400.0)


# ============================================================================================ energy accounting
@test
def t17_total_energy_adds_up_radio_plus_compute_and_every_item_is_reported():
    s = run("energy")
    parts = ["energy_data_j", "energy_beacon_j", "energy_routing_ctrl_j", "energy_sdn_health_j", "energy_member_to_ch_j",
             "energy_fl_models_j", "energy_inference_j", "energy_training_j", "energy_filter_j"]
    assert all(k in s for k in parts)
    assert abs(s["total_energy_all_j"] - (s["pkt_energy_total_j"] + s["compute_energy_all_j"])) < 1e-6
    assert s["energy_data_j"] > 0 and s["energy_beacon_j"] > 0 and s["energy_member_to_ch_j"] > 0
    assert s["energy_inference_j"] > 0 and s["energy_training_j"] > 0 and s["energy_filter_j"] > 0
    comp = s["energy_inference_j"] + s["energy_training_j"] + s["energy_filter_j"]
    assert abs(comp - s["compute_energy_all_j"]) < 1e-6
    assert s["total_energy_all_j"] >= s["pkt_energy_data_j"] + s["pkt_energy_beacon_j"]
    assert s["inference_macs_per_decision"] > 0 and "mn_ram_bytes" in s and "ch_ram_bytes" in s


@test
def t18_beacon_interval_trades_control_energy_against_nothing_free():
    fast = run("bi_fast", beacon_interval_s=0.25)
    slow = run("bi_slow", beacon_interval_s=1.0)
    assert fast["beacon_bytes"] > 2.5 * slow["beacon_bytes"] and fast["energy_beacon_j"] > 2.0 * slow["energy_beacon_j"]
    nometa = run("bi_nometa", beacon_meta=())
    withmeta = run("bi_meta")
    assert nometa["beacon_meta_bytes"] == 0 and withmeta["beacon_meta_bytes"] > 0 and nometa["beacon_bytes"] < withmeta["beacon_bytes"]


# ============================================================================================ FL
@test
def t19_fl_bytes_add_up_and_adaptive_fl_sends_less_than_periodic():
    kw = dict(episodes=20, steps_per_episode=200, n_nodes=60)
    per = run("fl_per", fl_mode="periodic", fedavg_round_episodes=2, **kw)
    ada = run("fl_ada", fl_min_updates=200, fl_drift_thr=0.10, fl_deliver_drift_thr=0.05, **kw)
    nofl = run("fl_none", fl_mode="periodic", fedavg_round_episodes=10 ** 6, **kw)
    for s in (per, ada, nofl):
        assert s["fl_total_bytes"] == s["bytes_member_to_ch"] + s["bytes_ch_to_sdn"] + s["bytes_sdn_to_nodes"], s["fl_total_bytes"]
    assert per["n_fl_rounds"] >= 9                                    # 20 episodes, a round every 2
    assert 1 <= ada["n_fl_rounds"] < per["n_fl_rounds"]               # aggregates only when a meaningful update exists
    assert ada["n_fl_checks_skipped"] > 0 and ada["n_fl_checks"] == 20          # the SDN checks every episode but rarely fires
    assert ada["bytes_ch_to_sdn"] + ada["bytes_sdn_to_nodes"] < 0.6 * (per["bytes_ch_to_sdn"] + per["bytes_sdn_to_nodes"])
    assert nofl["bytes_ch_to_sdn"] == 0 and nofl["n_fl_rounds"] == 0           # no upload, no aggregation ...
    assert nofl["bytes_sdn_to_nodes"] == nofl["fwd_delivery_bytes"]            # ... only the CH handing its OWN weights to its members
    assert ada["n_fwd_deliveries"] > 0 and ada["n_fwd_deliveries_skipped"] > 0          # CH -> member weight delivery is conditional too
    assert per["n_fwd_deliveries_skipped"] == 0
    assert per["energy_fl_models_j"] > ada["energy_fl_models_j"] > 0.0


@test
def t20_every_experience_the_ch_trains_on_was_paid_for():
    s = run("paid", episodes=4)
    assert s["bytes_member_to_ch"] > 0 and s["record_bytes_mean"] > 0
    assert s["total_train_steps"] > 0 and s["energy_training_j"] > 0


# ============================================================================================ cluster heads
@test
def t21_ch_hysteresis_does_not_increase_handovers():
    base = dict(ch_selection="threshold", episodes=8, steps_per_episode=80, n_nodes=40, retier_every=1)
    a = run("hys0", hysteresis=0.0, **base)
    b = run("hys8", hysteresis=0.08, incumbent_bonus=0.05, **base)
    assert b["n_handover_events"] <= a["n_handover_events"], (a["n_handover_events"], b["n_handover_events"])


@test
def t22_ch_cap_is_respected():
    s = run("cap", max_chs=3, ch_selection="link_aware", episodes=4)
    assert 1 <= s["n_cluster_heads"] <= 3, s["n_cluster_heads"]


# ============================================================================================ baselines
@test
def t23_non_learning_baselines_run_report_every_cost_and_aodv_pays_for_discovery():
    res = {}
    for p in BASELINES:
        res[p] = run_packet_baseline(p, n_nodes=30, traffic_load="medium", seed=0, episodes=3, steps_per_episode=60,
                                     phase=f"t_bl_{p}", base_dir=str(TMP))
        s = res[p]
        for k in ("pkt_pdr", "pkt_e2e_delay_ms", "total_energy_all_j", "total_ctrl_all_bytes", "fl_total_bytes", "pkt_loop_events"):
            assert k in s, (p, k)
        assert s["pkt_loop_events"] == 0 and s["fl_total_bytes"] == 0
        assert abs(s["total_energy_all_j"] - (s["pkt_energy_total_j"] + s["compute_energy_all_j"])) < 1e-9
    assert set(BASELINES) == {"aodv_like", "etx_shortest", "energy_aware", "hopcount", "geographic", "best_link", "random"}
    assert res["aodv_like"]["total_ctrl_all_bytes"] > 5 * res["etx_shortest"]["total_ctrl_all_bytes"]     # RREQ floods
    assert res["aodv_like"]["energy_routing_ctrl_j"] > 0


@test
def t24_learning_baselines_run_and_hierfavg_follows_liu_et_al():
    kw = dict(episodes=21, steps_per_episode=60, n_nodes=30)
    flat = run("b_flat", use_sdn=False, use_cmi=False, critical_events=False, use_td_error=False, pipeline_mode="sync",
               fl_mode="periodic", fedavg_round_episodes=10 ** 6, extra_feats=("hop",), **{k: v for k, v in kw.items() if k != "n_nodes"})
    cloud = run("b_cloud", use_sdn=False, use_cmi=False, critical_events=False, use_td_error=False, pipeline_mode="sync",
                learning_scheme="fedavg_cloud", **kw)
    hier = run("b_hier", use_sdn=True, use_cmi=False, critical_events=False, use_td_error=False, pipeline_mode="sync",
               learning_scheme="hierfavg", kappa1=5, kappa2=2, **kw)
    for s in (flat, cloud, hier):
        assert s["pkt_loop_events"] == 0 and s["total_energy_all_j"] > 0
    assert hier["bytes_ch_to_sdn"] > 0 and cloud["bytes_ch_to_sdn"] > 0 and cloud["n_fl_rounds"] >= 1       # both really aggregate


# ============================================================================================ pipeline
@test
def t25_experiment_registry_is_valid_and_complete():
    import run_studies as rs
    reg = rs.studies(6)
    need = {"baseline_low", "baseline_medium", "baseline_high", "ablation_medium", "ablation_high", "main", "main_on_candidate", "beacon",
            "fl_update", "scaling_N30", "scaling_N120", "scaling_N240", "cluster_cfg", "ch_selection", "threshold", "replay", "features", "reward_weights",
            "timing"}
    assert need <= set(reg), need - set(reg)
    allowed = set(inspect.signature(run_hierarchical_training).parameters)
    for name, sp in reg.items():
        assert sp["conditions"] or sp.get("baselines"), name
        ref = sp["reference"]
        assert ref in sp["conditions"] or ref in sp.get("baselines", {}), (name, ref)
        for cond, cfg in sp["conditions"].items():
            bad = set(cfg) - allowed
            assert not bad, (name, cond, bad)
        for cond, cfg in sp.get("baselines", {}).items():
            assert cfg["policy"] in BASELINES, (name, cond)
        sw = sp.get("sweep")
        if sw:
            assert set(sw["values"]) <= set(sp["conditions"]) | set(sp.get("baselines", {})), name
    abl = set(reg["ablation_medium"]["conditions"])
    for must in ("proposed", "wo_cmi", "wo_critical_events", "wo_td_error", "wo_async", "wo_fl", "wo_adaptive_fl_periodic",
                 "wo_sdn_random_ch", "wo_clustering_flat", "wo_metadata", "wo_target_net"):
        assert must in abl, must
    base = set(reg["baseline_medium"]["conditions"]) | set(reg["baseline_medium"]["baselines"])
    assert {"proposed", "flat_dqn", "fedavg_cloud", "hierfavg", "hierfavg_k5", "hierfavg_k20"} <= base and set(BASELINES) <= base
    assert set(reg["beacon"]["sweep"]["values"].values()) == {0.25, 0.5, 0.75, 1.0}
    assert {"periodic_2ep", "periodic_20ep", "adaptive_default", "no_fl"} <= set(reg["fl_update"]["conditions"])
    assert rs.DEFAULT_SEEDS == 4


@test
def t26_run_all_experiments_dry_run_lists_every_step_for_four_seeds():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_all_experiments.py"), "--dry_run", "--with_on_candidate"],
                       capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-500:]
    out = r.stdout
    for step in ("baseline_low", "baseline_medium", "baseline_high", "ablation_medium", "ablation_high", "main", "main_on_candidate", "beacon",
                 "fl_update", "scaling_N30", "scaling_N120", "scaling_N240", "scaling", "cluster_cfg", "ch_selection", "threshold", "replay", "features", "reward_weights",
                 "timing"):
        assert step in out, step
    src = (ROOT / "scripts" / "run_all_experiments.py").read_text()
    assert '"--seeds", type=int, default=4' in src          # 4 evaluation seeds for every step


@test
def t27_exporter_writes_tables_figures_and_the_data_behind_every_figure():
    import make_guideline_results as mg
    phase = "study_unit_test"
    res = TMP / "export_results"
    figs = TMP / "export_figures"
    for seed in (0, 1, 2):
        for tag, kw in {"proposed": {}, "flat_dqn": dict(use_sdn=False, use_cmi=False, critical_events=False)}.items():
            run_hierarchical_training(phase=f"{phase}/{tag}", base_dir=str(res), extra_tag=tag, **{**SMALL, "episodes": 3, "seed": seed, **kw})
        run_packet_baseline("etx_shortest", n_nodes=30, traffic_load="medium", seed=seed, episodes=3, steps_per_episode=60,
                            phase=f"{phase}/etx_shortest", base_dir=str(res), extra_tag="etx_shortest")
    tab = mg.export_study(phase, "proposed", order=["proposed", "flat_dqn", "etx_shortest"], fig_root=str(figs), results_dir=str(res))
    assert tab is not None and len(tab) == 3
    rep, fig = res / phase / "_report", figs / phase
    for f in ("table_mean_ci.csv", "table_mean_ci.md", "table_mean_ci.tex", "per_seed_metrics.csv", "tests_vs_reference.csv", "pareto.csv",
              "energy_breakdown.csv", "comm_breakdown.csv", "all_runs_summary.csv"):
        assert (rep / f).exists() and (rep / f).stat().st_size > 0, f
    for f in ("fig_overview.png", "fig_pdr.png", "fig_delay.png", "fig_energy_total.png", "fig_comm_bytes.png", "fig_energy_breakdown.png",
              "fig_comm_breakdown.png", "fig_pareto.png", "fig_curves_pdr.png", "fig_curves_delay.png", "INDEX.md"):
        assert (fig / f).exists() and (fig / f).stat().st_size > 0, f
    for png in fig.glob("fig_*.png"):
        if png.name != "fig_overview.png":
            assert (fig / "data" / png.name.replace(".png", ".csv")).exists(), f"no data file behind {png.name}"
    import pandas as pd
    seeds = pd.read_csv(rep / "per_seed_metrics.csv")
    assert set(seeds.seed) == {0, 1, 2} and {"proposed", "flat_dqn", "etx_shortest"} == set(seeds.condition)
    t = pd.read_csv(rep / "tests_vs_reference.csv")
    assert {"mean_diff", "ci95_lo", "ci95_hi", "p_holm", "cohen_dz"} <= set(t.columns)
    pareto = pd.read_csv(rep / "pareto.csv")
    assert {"pdr_floor", "feasible_pdr", "pareto_optimal"} <= set(pareto.columns)
    assert "Total energy, ALL costs (J)" in (rep / "table_mean_ci.md").read_text()


@test
def t28_statistics_helpers():
    from result_io import ci_paired, holm
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06]) and (adj >= np.array([0.01, 0.04, 0.03])).all()
    lo, hi = ci_paired(np.array([1.0, 2.0, 3.0, 2.0]))
    assert lo < 2.0 < hi


@test
def t29_legacy_5_16_4_model_and_old_backends_are_gone():
    assert not hasattr(tiny_dqn, "TinyDQN") and not hasattr(tiny_dqn, "normalize_features")
    sig = set(inspect.signature(run_hierarchical_training).parameters)
    assert not ({"model_arch", "slot_prior", "use_metadata", "beacon_delay_field", "env_backend", "ns3_mode"} & sig)
    for gone in ("pytorch/train_loop.py", "pytorch/ns3gym_env.py", "scripts/run_full_simulation.py", "scripts/run_full_ns3_simulation.py",
                 "scripts/run_ablation_main.py", "scripts/run_threshold_sweep.py"):
        assert not (ROOT / gone).exists(), gone
    src = "".join((ROOT / "pytorch" / f).read_text() for f in ("tiny_dqn.py", "hierarchical_train.py", "packet_env.py", "sim_env.py"))
    assert "TinyDQN" not in src and "5-16-4" not in src
    s = run("final", episodes=2)
    assert s["model_params"] == 129 and s["pkt_loop_events"] == 0


# ============================================================================================ literature baselines
@test
def t30_double_dqn_target_selects_with_online_and_evaluates_with_target():
    qo = torch.tensor([[1.0, 5.0, 3.0], [9.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    qt = torch.tensor([[10.0, 2.0, 7.0], [4.0, 6.0, 8.0], [5.0, 5.0, 5.0]])
    m = torch.tensor([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    v = masked_double_q_batch(qo, qt, m)
    assert torch.allclose(v, torch.tensor([2.0, 6.0, 0.0])), v          # row0: online picks #1 -> target 2 (not max 10); row1: #0 masked -> tie #1; row2: no candidate -> 0
    assert float(masked_max_q_batch(qt, m)[0]) == 10.0                    # the plain target max would have been 10: that is exactly the over-estimation double DQN removes


@test
def t31_server_step_is_fedavg_for_beta_one_and_damped_otherwise():
    prev = {"w": torch.ones(3), "n": torch.tensor(5)}
    new = {"w": 3 * torch.ones(3), "n": torch.tensor(7)}
    assert torch.allclose(_server_step(prev, new, 1.0)["w"], new["w"])
    assert torch.allclose(_server_step(prev, new, 0.5)["w"], 2 * torch.ones(3))
    assert torch.allclose(_server_step(prev, new, 0.0)["w"], prev["w"])
    assert int(_server_step(prev, new, 0.5)["n"]) == 7                    # integer buffers are copied, not blended
    assert float(prev["w"][0]) == 1.0                                     # inputs are not modified in place


@test
def t32_literature_baselines_are_registered_in_every_study_that_compares_baselines():
    import run_studies as rs
    reg = rs.studies(6)
    names = set(rs.LITERATURE)
    assert names == {"manogaran_ddqn_fl", "suresh_fdrl", "fedada"} and set(rs.LITERATURE_NAMES) == names
    allowed = set(inspect.signature(run_hierarchical_training).parameters)
    for c, kw in {**rs.LITERATURE, **rs.LITERATURE_H32}.items():
        assert kw["learning_scheme"] == "hierfavg" and not (set(kw) - allowed), c
    for st in ("baseline_low", "baseline_medium", "baseline_high"):
        assert names <= set(reg[st]["conditions"]), st
    for n in (30, 120, 240):
        assert names <= set(reg[f"scaling_N{n}"]["conditions"]), n
    assert set(rs.LITERATURE_H32) <= set(reg["literature_capacity"]["conditions"])
    assert rs.LITERATURE["manogaran_ddqn_fl"]["double_dqn"] and rs.LITERATURE["suresh_fdrl"]["server_lr"] < 1.0 and rs.LITERATURE["fedada"]["fedada"]
    # unspecified hyper-parameters are the SAME as HierFAVG's -> the only differences are the mechanisms the papers describe
    for c in names:
        assert rs.LITERATURE[c]["kappa1"] == 10 and rs.LITERATURE[c]["kappa2"] == 2 and "n_hidden" not in rs.LITERATURE[c], c
    for bad in (dict(fedada=True), dict(double_dqn=True, target_net=False), dict(learning_scheme="hierfavg", cloud_trigger="nope")):
        try:
            run("bad", episodes=1, steps_per_episode=10, **bad)
        except ValueError:
            continue
        raise AssertionError(f"should have been rejected: {bad}")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_literature_baselines.py"), "--help"], capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0 and "--scalability" in r.stdout and "--capacity" in r.stdout and "N = 60" in r.stdout


@test
def t33_literature_baselines_run_aggregate_and_differ_from_hierfavg_only_where_the_papers_do():
    import run_studies as rs
    base = {**rs.BASE, **rs.PACKET, "seed": 0}                 # production horizon (40 x 200): a cloud round needs this many events
    out = {}
    for c in ("hierfavg", "manogaran_ddqn_fl", "suresh_fdrl", "fedada"):
        out[c] = run("lit_" + c, **{**base, **rs.learned_baselines()[c]})
        s = out[c]
        assert s["pkt_loop_events"] == 0 and s["total_energy_all_j"] > 0 and s["model_params"] == 129, c
        assert s["edge_agg_rounds"] >= 1 and s["bytes_ch_to_sdn"] > 0, c
    h, m, su, f = (out[k] for k in ("hierfavg", "manogaran_ddqn_fl", "suresh_fdrl", "fedada"))
    assert h["double_dqn"] is False and h["server_lr"] == 1.0 and h["fedada"] is False
    assert h["kappa1_final"] == h["kappa1_mean"] == 10                   # plain HierFAVG keeps its fixed schedule
    assert m["double_dqn"] is True and su["server_lr"] == 0.5 and su["double_dqn"] is False
    assert m["cloud_agg_rounds"] >= 1 and su["cloud_agg_rounds"] >= 1    # the pooled trigger lets the global model sync although heads rotate
    assert f["fedada"] is True and 2 <= f["kappa1_final"] <= 40 and 1 <= f["kappa2_final"] < f["kappa1_final"]
    assert f["kappa1_mean"] != 10.0 or f["kappa1_final"] != 10           # the schedule was actually re-derived from the measured statistics
    assert (m["pkt_pdr"], m["total_energy_all_j"]) != (h["pkt_pdr"], h["total_energy_all_j"])
    assert (su["pkt_pdr"], su["total_energy_all_j"]) != (h["pkt_pdr"], h["total_energy_all_j"])


# ============================================================================================ network-size study
@test
def t34_size_study_changes_only_the_size_and_its_60_node_point_is_the_main_experiment():
    import run_studies as rs
    assert rs.SCALE_NODES == (30, 60, 120, 240) and rs.BASE["n_nodes"] == 60 and rs.AREA_M == packet_env.AREA
    assert rs.scale_cfg(60) == {}                                          # the main network is not re-parameterised
    assert rs.scaling_phase(60) == "study_baseline_medium" and rs.scaling_phase(120) == "study_scaling_N120"
    for n in (30, 120, 240):
        sc = rs.scale_cfg(n)
        assert set(sc) == {"n_nodes", "area_size", "max_chs", "steps_per_episode"}, sc
        assert abs(n / sc["area_size"] ** 2 - 60 / rs.AREA_M ** 2) < 1e-12                       # node density is constant
        assert sc["steps_per_episode"] * 60 == rs.BASE["steps_per_episode"] * n                   # events per node (= simulated time per episode) constant
        assert sc["max_chs"] * 10 == n                                                            # one cluster head per 10 nodes, as at N = 60
        spec = rs.scaling_spec(n)
        assert spec["reference"] == "proposed" and spec["load"] == "medium"
        base = rs.baseline_spec("medium")
        for c, kw in spec["conditions"].items():
            # every method has EXACTLY its baseline_medium settings plus the four size parameters - nothing else differs
            assert kw == {**base["conditions"][c], **sc}, (n, c)
        for c, kw in spec["baselines"].items():
            assert kw == {**base["baselines"][c], **{k: v for k, v in sc.items() if k != "max_chs"}}, (n, c)
    assert len(set(sum([[c for c in rs.scaling_spec(n)["conditions"]] for n in (30, 120, 240)], []))) == len(rs.scaling_spec(30)["conditions"])
    assert rs.runs_per_seed("scaling_N240") == 9


@test
def t35_scaling_report_normalises_per_node_and_pairs_methods_at_the_same_n():
    import make_scaling_report as msr
    import run_studies as rs
    root = TMP / "scale_results"
    rng = np.random.RandomState(0)
    fams = list(rs.SCALING_FAMILIES) + list(rs.SCALING_NON_LEARNING)
    for n in (30, 60):
        for f in fams:
            for seed in range(3):
                d = root / rs.scaling_phase(n) / f / f"run_seed{seed}"
                d.mkdir(parents=True)
                shift = {"proposed": 0.0}.get(f, 0.05)
                json.dump(dict(seed=seed, n_nodes=n, steps_per_episode=200 * n // 60, episodes=40, traffic_load="medium",
                               area_size=None if n == 60 else 400 * (n / 60) ** 0.5, max_chs=n // 10), open(d / "config.json", "w"))
                json.dump(dict(pkt_pdr_last10=0.5 + shift + 0.01 * seed, pkt_e2e_delay_ms_last10=20.0 + 5 * seed + 10 * shift,
                               total_energy_all_j=10.0 * n * (1 + shift) + seed, total_ctrl_all_bytes=1000.0 * n * (1 + shift), fl_total_bytes=100.0 * n,
                               pkt_active_sources=n, pkt_delivered=1000 * n, beacon_bytes=1.0, bytes_member_to_ch=1.0, bytes_ch_to_sdn=1.0,
                               bytes_sdn_to_nodes=1.0), open(d / "summary.json", "w"))
    tab = msr.main(results_dir=str(root), fig_root=str(root / "figs"))
    assert tab is not None
    t = tab[(tab.family == "proposed") & (tab.metric == "energy_per_node_j")].sort_values("N")
    assert np.allclose(t["mean"].values, [10.0 + 1.0 / 30, 10.0 + 1.0 / 60], atol=1e-9)    # total (10 N + seed) / N: per-node values are comparable across N
    tot = tab[(tab.family == "proposed") & (tab.metric == "total_energy_j")].sort_values("N")
    assert np.allclose(tot["mean"].values, [300.0 + 1.0, 600.0 + 1.0])                       # while the network-wide totals scale with N
    tests = pd.read_csv(root / "study_scaling" / "_report" / "tests_vs_proposed_by_N.csv")
    assert set(tests.N) == {30, 60} and (tests.n_pairs == 3).all() and "p_holm" in tests
    assert all(c.endswith("minus proposed") for c in tests.comparison)               # a method is only ever compared with the proposed method at the same N
    st = pd.read_csv(root / "study_scaling" / "_report" / "settings_by_N.csv")
    assert st.density_nodes_per_km2.nunique() == 1 and list(st.steps_per_episode) == [100, 200] and list(st.max_chs) == [3, 6]
    for f in ("fig_scaling.png", "fig_scaling_efficiency.png", "fig_scaling_totals.png", "INDEX.md", "data/fig_scaling.csv", "data/fig_scaling_relative.csv"):
        assert (root / "figs" / "study_scaling" / f).exists(), f


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("t") and k[1:3].isdigit() and callable(v)]
    t0 = time.time()
    for t in tests:
        t()
        name, ok, dt, tb = _out[-1]
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({dt:.1f}s)")
        if not ok:
            print(tb)
    shutil.rmtree(TMP, ignore_errors=True)
    failed = [o for o in _out if not o[1]]
    print(f"\n{len(_out) - len(failed)}/{len(_out)} tests passed in {time.time() - t0:.0f}s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

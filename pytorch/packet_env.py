"""
RA-HFRL - PACKET-LEVEL multi-hop routing environment (validation substitute for NS-3).

NOT NS-3. It is a discrete-event packet simulator written in Python, so it can be run and tested
anywhere. Unlike sim_env.WMNRoutingEnv (one isolated decision per event, modelled delivery), here:
  * packets are generated at sources (Poisson), forwarded HOP BY HOP to a gateway, each hop is a
    routing decision of the Tiny-DQN (or of a baseline policy),
  * every node is a FIFO queue (capacity QCAP, drop on overflow, queueing delay),
  * each hop is a lossy wireless link (log-distance path loss + static shadowing -> packet
    reception ratio), with up to MAX_TRIES link-layer attempts; each attempt costs air time,
  * radio energy (first-order model) is DEDUCTED from node batteries: data packets AND, when
    this env is used by hierarchical_train, experience records, SDN control messages and model
    uploads/broadcasts (hooks: charge_energy). Nodes die at 0 J and stop forwarding.
Measured at packet level: PDR (delivered/(delivered+dropped)), end-to-end delay, throughput,
hop count, energy, alive nodes, first observed node death.

Matched comparison: packet arrivals use their own RNG, and per-attempt reception draws are a
deterministic function of (seed, packet, hop, attempt) (common random numbers), so every policy
on the same seed faces the identical arrival process and channel randomness.

Same interface as WMNRoutingEnv, so run_hierarchical_training(env_backend="packet") works
unchanged (CMI filter, TD ranking, SDN tiering, FedAvg, async pipeline all apply).
"""
import heapq
import math
import random
import zlib
from collections import deque
from dataclasses import dataclass

import torch

from cmi_filter import RoutingEvent
from rewards import compute_reward
from sim_env import RoutingStep, _NodeState

AREA = 400.0
PT_DBM, PL0_DB, PL_EXP = 12.0, 40.0, 3.0        # RSSI(d) = 12 - 40 - 30*log10(d)  (d in m)
RSSI_MIN_LINK = -92.0                            # usable link threshold (~100 m)
PRR_CENTRE, PRR_WIDTH = -88.0, 2.0               # PRR = sigmoid((RSSI+88)/2)
SHADOW_STD_DB = 3.0
PAYLOAD_BITS = 1024                              # 128-byte data packet
MAX_TRIES = 4
T_ATT_S, BACKOFF_S = 0.006, 0.004                # one attempt = 6 ms air time + U(0,4 ms) backoff
QCAP = 20
TTL = 10
E_ELEC, EPS_AMP = 50e-9, 100e-12                 # J/bit, J/bit/m^2 (first-order radio model)
RATE_PER_NODE = {"low": 4.0, "medium": 10.0, "high": 20.0}   # packets/s generated per active node
ENERGY_REWARD_SCALE = 5000.0                     # 1 mJ -> 5 "J-equivalents" in compute_reward's energy term
DELAY_MAX_MS = 60.0                              # delay normalisation of the packet-level reward

# ---- v10 (guideline): routing-beacon model & candidate-feature ranges (FIXED physical ranges, values clipped) ----
BEACON_HDR_B = 10         # MAC header + type/seq + node id of the EXISTING routing beacon
BEACON_BASE_B = 4         # EXISTING payload: sink-tree cost / hop count + parent (what ETX/hop routing already sends)
BEACON_FIELD_B = {"queue": 1, "energy": 1, "delay": 1}   # extra METADATA, 1 byte each (quantised to 8 bit)
BEACON_MIN_GAP_S = 0.02   # an event-triggered beacon is not sent more often than this per node
DELAY_NORM_MS = 60.0      # D_i / DELAY_NORM_MS, clipped to [0,1]
HOP_MAX = float(TTL)      # H_i / HOP_MAX, clipped to [0,1]
PCOST_MAX = 12.0          # path-ETX-to-sink advertised in the EXISTING routing beacon / PCOST_MAX, clipped to [0,1]
SDN_REPORT_B = 4          # node -> SDN congestion report (id, queue)


def _u(seed, pid, hop, att, salt=0):
    return zlib.crc32(f"{seed}|{pid}|{hop}|{att}|{salt}".encode()) / 4294967296.0


def tx_energy_j(bits, d):
    return bits * (E_ELEC + EPS_AMP * d * d)


def rx_energy_j(bits):
    return bits * E_ELEC


@dataclass
class _Pending:
    pid: int
    node: int
    t: float
    qlen: int
    cands: list
    hops: int
    t0: float


class PacketRoutingEnv:
    def __init__(self, n_nodes=60, traffic_load="medium", seed=0, sdn_controller=None,
                 sdn_retier_every_episode=True, energy_max_j=1.0, reward_weights=None,
                 max_cands=4, extra_feats=None, beacon_interval_s=0.0, beacon_fields=("queue", "energy"),
                 beacon_trigger=False, beacon_trigger_thr=0.25, sdn_push_interval_s=0.0, sdn_report_thr=0.2,
                 cont_congestion=False, area_size=None):
        """v10 options (all OFF by default = exact v9 behaviour):
          max_cands        candidate slots K (v9: 4).  The shared candidate DQN accepts any K.
          extra_feats      None = no per-candidate rows (non-learning baselines).  A tuple (possibly empty) of extras
                           ("hop","pcost","cong","rssi") switches ON
                           the per-candidate feature rows [Q_i,E_i,ETX_i,D_i,E_own]+extras for CandidateDQN.
          beacon_interval_s  >0: periodic routing beacons are SIMULATED and CHARGED (TX at the farthest neighbour,
                           RX at every alive neighbour; header + original payload + metadata bytes).  Neighbour
                           queue/energy used as features are the values of the LAST beacon (stale), not oracle values.
          beacon_fields    metadata appended to the existing beacon: subset of ("queue","energy","delay"); () = none.
          beacon_trigger   also send an off-schedule beacon when this node's queue moved by >= beacon_trigger_thr.
          sdn_push_interval_s  >0: the SDN congestion view reaches nodes only via a charged periodic flood, and nodes
                           report to the SDN only when their queue moved by >= sdn_report_thr (charged, event-triggered).
          cont_congestion  reward uses the next hop's CONTINUOUS queue occupancy instead of the Buffer>80% bit."""
        assert traffic_load in RATE_PER_NODE
        self.n_nodes, self.seed, self.traffic_load = n_nodes, seed, traffic_load
        self.max_cands = int(max_cands)
        self.extra_feats = tuple(extra_feats) if extra_feats is not None else None
        self.beacon_interval_s = float(beacon_interval_s)
        self.beacon_fields = tuple(beacon_fields)
        self.beacon_trigger, self.beacon_trigger_thr = bool(beacon_trigger), float(beacon_trigger_thr)
        self.sdn_push_interval_s, self.sdn_report_thr = float(sdn_push_interval_s), float(sdn_report_thr)
        self.cont_congestion = bool(cont_congestion)
        self.area_size = float(area_size) if area_size else AREA     # scalability study keeps node density constant
        self.reward_weights = reward_weights          # rewards.RewardWeights or None (default weights)
        self.rng = random.Random(seed)
        self.sdn, self.sdn_retier_every_episode = sdn_controller, sdn_retier_every_episode
        self.episode_counter = -1
        init_rng = random.Random(seed + 100000)
        self.nodes = [_NodeState(energy_j=energy_max_j * init_rng.uniform(0.5, 1.0), energy_max_j=energy_max_j,
                                 avg_buffer=0.0, avg_delay=15.0) for _ in range(n_nodes)]
        pos_rng = random.Random(seed)       # identical positions to WMNRoutingEnv for the same seed
        self.positions = {i: (pos_rng.uniform(0, self.area_size), pos_rng.uniform(0, self.area_size)) for i in range(n_nodes)}
        self.gw = n_nodes
        self.gw_xy = (self.area_size / 2, self.area_size / 2)
        self._build_topology()
        self.alive = [True] * n_nodes
        self.first_death_t = None
        self.dep = [deque() for _ in range(n_nodes)]       # departure times of packets in each queue
        self.busy_until = [0.0] * n_nodes
        self.heap, self._seq, self.pid = [], 0, 0
        self.pkts = {}
        self.gen_log = []                   # (pid, time, source) of every generated packet (matched-arrival check)
        self.time = 0.0
        self.etx_est = {}                  # per-link ETX estimate (EWMA of observed attempts), init 2.0
        self.gen_rng = random.Random(seed + 777001)
        self.rate_total = max(1e-6, len(self.active) * RATE_PER_NODE[traffic_load])
        self.next_gen = self.gen_rng.expovariate(self.rate_total)
        self._pending = None
        self._last_outcome = False
        self.energy_data_j = 0.0
        self.energy_overhead_j = 0.0
        self.tot = self._new_stats()
        self.loop_events = 0                 # packets that tried to revisit a node (must stay 0: loop-free by construction)
        self._last_route_failure = False
        self.ep = self._new_stats()
        self.ep_history = []
        # ---- v10: beacon / SDN-report accounting ----
        self.link_delay = {}                                 # per-link EWMA of the MAC-layer send->ACK delay (ms), LOCAL
        self.beacon_tab = {i: (0.0, 1.0, 15.0) for i in range(n_nodes)}   # last beaconed (queue frac, energy frac, avg delay ms)
        self.beacon_n = 0
        self.beacon_trig_n = 0
        self.beacon_bytes_base = 0
        self.beacon_bytes_meta = 0
        self.e_beacon_base_j = 0.0
        self.e_beacon_meta_j = 0.0
        self.sdn_report_n = 0
        self.sdn_report_bytes = 0
        self.sdn_push_n = 0
        self.sdn_push_bytes = 0
        self.e_sdnctl_j = 0.0
        self.cong_view = {}                                  # SDN congestion map as last PUSHED to the nodes
        self._sdn_last_report = {}
        self._last_beacon_t = {}
        self._beacon_rng = random.Random(seed + 55555)
        self.next_beacon = ({i: self._beacon_rng.uniform(0, self.beacon_interval_s) for i in range(n_nodes)}
                            if self.beacon_interval_s > 0 else {})
        self._next_beacon_min = min(self.next_beacon.values()) if self.next_beacon else float("inf")
        self.next_push = self.sdn_push_interval_s if (self.sdn_push_interval_s > 0 and self.sdn is not None) else float("inf")
        if self.sdn is not None:
            self._sdn_retier()

    # ------------------------------------------------------------ topology
    def _xy(self, i):
        return self.gw_xy if i == self.gw else self.positions[i]

    def dist(self, a, b):
        (x1, y1), (x2, y2) = self._xy(a), self._xy(b)
        return math.hypot(x1 - x2, y1 - y2)

    def _build_topology(self):
        n = self.n_nodes
        sh = random.Random(self.seed + 31337)
        self.rssi, self.prr, self.nbrs = {}, {}, {i: [] for i in range(n + 1)}
        for a in range(n + 1):
            for b in range(a + 1, n + 1):
                d = max(1.0, self.dist(a, b))
                r = PT_DBM - PL0_DB - 10 * PL_EXP * math.log10(d) + sh.gauss(0, SHADOW_STD_DB)
                if r >= RSSI_MIN_LINK:
                    p = 1.0 / (1.0 + math.exp(-(r - PRR_CENTRE) / PRR_WIDTH))
                    for x, y in ((a, b), (b, a)):
                        self.rssi[(x, y)], self.prr[(x, y)] = r, p
                        self.nbrs[x].append(y)
        # hop count and ETX-shortest-path cost to the gateway (static graph)
        self.hops = {self.gw: 0}
        dq = deque([self.gw])
        while dq:
            u = dq.popleft()
            for v in self.nbrs[u]:
                if v not in self.hops:
                    self.hops[v] = self.hops[u] + 1
                    dq.append(v)
        self.path_etx = {self.gw: 0.0}
        pq = [(0.0, self.gw)]
        while pq:
            c, u = heapq.heappop(pq)
            if c > self.path_etx.get(u, 1e18):
                continue
            for v in self.nbrs[u]:
                w = c + 1.0 / max(0.05, self.prr[(v, u)])
                if w < self.path_etx.get(v, 1e18):
                    self.path_etx[v] = w
                    heapq.heappush(pq, (w, v))
        self.active = [i for i in range(n) if i in self.hops]      # nodes that can reach the gateway


    # ------------------------------------------------------------ v10: beacons, SDN reports, candidate features
    def _queue_frac(self, i, t):
        return min(1.0, sum(1 for x in self.dep[i] if x > t) / QCAP)

    def _bcast_energy(self, node, nbytes):
        """One local broadcast of nbytes: TX at the farthest neighbour's distance, RX at every alive neighbour."""
        nb = self.nbrs[node]
        if not nb:
            return 0.0, 0
        d = max(1.0, max(self.dist(node, v) for v in nb))
        rx = [v for v in nb if v != self.gw and self.alive[v]]
        bits = 8 * nbytes
        e_tx = tx_energy_j(bits, d)
        e_rx = rx_energy_j(bits)
        self.charge_energy(node, e_tx, overhead=False)
        for v in rx:
            self.charge_energy(v, e_rx, overhead=False)
        return e_tx + e_rx * len(rx), len(rx)

    def _send_beacon(self, node, t, triggered=False):
        meta_b = sum(BEACON_FIELD_B[f] for f in self.beacon_fields)
        base_b = BEACON_HDR_B + BEACON_BASE_B
        e, _ = self._bcast_energy(node, base_b + meta_b)
        share = meta_b / float(base_b + meta_b)
        self.e_beacon_meta_j += e * share
        self.e_beacon_base_j += e * (1.0 - share)
        self.beacon_bytes_base += base_b
        self.beacon_bytes_meta += meta_b
        self.beacon_n += 1
        self.beacon_trig_n += int(triggered)
        self._last_beacon_t[node] = t
        self.beacon_tab[node] = (self._queue_frac(node, t), self.nodes[node].energy_j / self.nodes[node].energy_max_j,
                                 self.nodes[node].avg_delay)

    def _run_beacons(self, t):
        """Send every periodic beacon due up to time t (each node has its own phase)."""
        if t < self._next_beacon_min:
            return
        for i in range(self.n_nodes):
            while self.next_beacon[i] <= t:
                tb = self.next_beacon[i]
                self.next_beacon[i] += self.beacon_interval_s
                if self.alive[i]:
                    self._send_beacon(i, tb)
        self._next_beacon_min = min(self.next_beacon.values())

    def _sdn_report(self, node, q_frac, t):
        """Event-triggered node -> SDN congestion report (charged as a direct uplink, like the other SDN control msgs)."""
        last = self._sdn_last_report.get(node)
        if last is not None and abs(q_frac - last) < self.sdn_report_thr:
            return
        self._sdn_last_report[node] = q_frac
        self.sdn.update_buffer_state(node, q_frac)
        d = max(1.0, self.dist(node, self.gw))
        e = tx_energy_j(8 * SDN_REPORT_B, d)
        self.charge_energy(node, e, overhead=False)
        self.e_sdnctl_j += e
        self.sdn_report_n += 1
        self.sdn_report_bytes += SDN_REPORT_B

    def _run_sdn_push(self, t):
        """Periodic SDN -> nodes congestion map (1 byte/node), delivered by a flood: every alive node re-broadcasts once."""
        while self.next_push <= t:
            self.next_push += self.sdn_push_interval_s
            self.cong_view = dict(self.sdn.global_buffer_state)
            nbytes = BEACON_HDR_B + self.n_nodes
            for i in range(self.n_nodes):
                if self.alive[i]:
                    e, _ = self._bcast_energy(i, nbytes)
                    self.e_sdnctl_j += e
            self.sdn_push_n += 1
            self.sdn_push_bytes += nbytes

    def _cong_of(self, v):
        if self.sdn is None:
            return 0.0                                   # no SDN -> no global congestion information
        if self.sdn_push_interval_s > 0:
            return float(self.cong_view.get(v, 0.0))     # stale, pushed view
        return float(self.sdn.global_buffer_state.get(v, 0.0))   # v9 oracle (uncharged) view

    @property
    def n_feats(self):
        return 5 + (len(self.extra_feats) if self.extra_feats is not None else 0)

    @property
    def feature_names(self):
        return ("queue", "energy", "etx", "delay", "own_energy") + tuple(self.extra_feats or ())

    def _cand_rows(self, node, cands):
        """(K, F) candidate feature rows seen by `node`: neighbour queue/energy (and delay) come from the LAST BEACON
        (stale) when metadata is on, RSSI/ETX/link-delay are the node's own local measurements."""
        K, F = self.max_cands, self.n_feats
        rows = torch.zeros(K, F)
        ns = self.nodes[node]
        e_own = min(1.0, ns.energy_j / ns.energy_max_j)
        meta_q = "queue" in self.beacon_fields
        meta_e = "energy" in self.beacon_fields
        meta_d = "delay" in self.beacon_fields
        for k, v in enumerate(cands[:K]):
            if v == self.gw:
                q_v, e_v, d_adv = 0.0, 1.0, 0.0
            else:
                q_v, e_v, d_adv = self.beacon_tab[v] if self.beacon_interval_s > 0 else (
                    self._queue_frac(v, self.time), self.nodes[v].energy_j / self.nodes[v].energy_max_j, self.nodes[v].avg_delay)
            etx = (max(1.0, min(6.0, self.etx_est.get((node, v), 2.0))) - 1.0) / 5.0
            d = (d_adv if meta_d else self.link_delay.get((node, v), 15.0))
            f = [q_v if meta_q else 0.0, e_v if meta_e else 0.0, etx, min(1.0, d / DELAY_NORM_MS), e_own]
            for x in (self.extra_feats or ()):
                if x == "hop":
                    f.append(min(1.0, self.hops.get(v, HOP_MAX) / HOP_MAX))
                elif x == "pcost":      # route cost of the neighbour to the sink, already carried by an ETX/sink-tree beacon
                    f.append(min(1.0, self.path_etx.get(v, PCOST_MAX) / PCOST_MAX))
                elif x == "cong":
                    f.append(0.0 if v == self.gw else min(1.0, self._cong_of(v)))
                elif x == "rssi":
                    f.append(max(0.0, min(1.0, (self.rssi[(node, v)] + 90.0) / 60.0)))
            rows[k] = torch.tensor(f, dtype=torch.float32)
        return rows

    # ------------------------------------------------------------ bookkeeping
    def _new_stats(self):
        return dict(gen=0, deliv=0, d_queue=0, d_link=0, d_dead=0, d_noroute=0, d_ttl=0, e2e=[], hops=[],
                    bits=0, t_start=self.time if hasattr(self, "time") else 0.0)

    def _sdn_retier(self):
        self.sdn.retier({i: self.nodes[i].energy_j / self.nodes[i].energy_max_j for i in range(self.n_nodes)},
                        episode=self.episode_counter)

    def reset_episode(self):
        self.episode_counter += 1
        if (self.sdn is not None and self.sdn_retier_every_episode
                and self.episode_counter % max(1, getattr(self, "retier_every", 1)) == 0):
            self._sdn_retier()

    def energy_fairness_stats(self):
        f = [ns.energy_j / ns.energy_max_j for ns in self.nodes]
        m = sum(f) / len(f)
        return {"mean_energy_frac": m, "std_energy_frac": (sum((x - m) ** 2 for x in f) / len(f)) ** 0.5,
                "n_depleted": sum(1 for x in f if x <= 0.001), "min_energy_frac": min(f)}

    def charge_energy(self, node_id, joules, overhead=True):
        """Deduct radio energy from a node battery (experience / control / model traffic)."""
        if node_id is None or node_id >= self.n_nodes or joules <= 0:
            return
        if overhead:
            self.energy_overhead_j += joules
        ns = self.nodes[node_id]
        ns.energy_j = max(0.0, ns.energy_j - joules)
        if ns.energy_j <= 0.0 and self.alive[node_id]:
            self.alive[node_id] = False
            if self.first_death_t is None:
                self.first_death_t = self.time

    def n_alive(self):
        return sum(self.alive)

    def _drop(self, kind, pid):
        self.tot[kind] += 1
        self.ep[kind] += 1
        self.pkts.pop(pid, None)

    # ------------------------------------------------------------ event loop
    def _candidates(self, u, visited=()):
        """Loop-free forwarding set.  (1) strict hop-gradient: only neighbours that are CLOSER to the gateway than u, so a packet's hop
        distance strictly decreases and a loop is impossible; (2) a node already on the packet's path is excluded (belt and braces);
        (3) dead nodes are excluded."""
        c = [v for v in self.nbrs[u] if self.hops.get(v, 99) < self.hops[u] and (v == self.gw or self.alive[v]) and v not in visited]
        # slot order = ETX path cost (link ETX + remaining ETX to the gateway): slot 0 is the
        # ETX-shortest-path next hop, slots 1-3 the alternatives. The Tiny-DQN learns WHEN to deviate.
        c.sort(key=lambda v: 1.0 / max(0.05, self.prr[(u, v)]) + self.path_etx.get(v, 1e9))
        return c[:self.max_cands]

    def step(self) -> RoutingStep:
        while True:
            if self.heap and self.heap[0][0] <= self.next_gen:
                t, _, pid, node = heapq.heappop(self.heap)
            else:
                t = self.next_gen
                node = self.gen_rng.choice(self.active)
                pid = self.pid
                self.pid += 1
                self.pkts[pid] = dict(t0=t, hops=0, path=[node])
                self.gen_log.append((pid, round(t, 9), node))
                self.tot["gen"] += 1
                self.ep["gen"] += 1
                self.next_gen += self.gen_rng.expovariate(self.rate_total)
            self.time = t
            if self.beacon_interval_s > 0:
                self._run_beacons(t)
            if self.next_push < float("inf"):
                self._run_sdn_push(t)
            pk = self.pkts[pid]
            if not self.alive[node]:
                self._drop("d_dead", pid); continue
            q = self.dep[node]
            while q and q[0] <= t:
                q.popleft()
            if len(q) >= QCAP:
                self._drop("d_queue", pid); continue
            if pk["hops"] >= TTL:
                self._drop("d_ttl", pid); continue
            cands = self._candidates(node, pk.get("path", ()))
            if not cands:
                self._drop("d_noroute", pid); continue
            return self._make_step(pid, node, t, len(q), cands, pk)

    def _make_step(self, pid, node, t, qlen, cands, pk):
        ns = self.nodes[node]
        K = self.max_cands
        n_valid = len(cands)
        valid_mask = torch.tensor([1] * n_valid + [0] * (K - n_valid))
        own_q = qlen / QCAP
        meta = RoutingEvent(0.0, 0.0, 0.0, 0.0, 0.0)               # CMI deltas are filled from the candidate features below
        cand_feats, critical = None, False
        if self.extra_feats is not None:
            cand_feats = self._cand_rows(node, cands)
            summ = cand_feats[:n_valid].mean(0)                      # node's view of its neighbourhood
            prev = getattr(ns, "prev_summary", None)
            meta.deltas = tuple((summ - prev).abs().tolist()) if prev is not None else tuple([0.0] * self.n_feats)
            ns.prev_summary = summ
            critical = n_valid < getattr(ns, "prev_ncand", n_valid)  # a neighbour disappeared (died / no progress left)
            ns.prev_ncand = n_valid
        cong = [False] * K
        for i, v in enumerate(cands):
            if v == self.gw:
                continue
            if self.extra_feats is not None or self.cont_congestion:
                cong[i] = self._queue_frac(v, t) > 0.8              # next hop's REAL queue (learned from the ACK)
            else:
                cong[i] = (self.sdn.congestion_bit(v) if self.sdn is not None else ns.avg_buffer > 0.8)
        quality = [self.prr[(node, v)] for v in cands] + [0.0] * (K - n_valid)
        self._pending = _Pending(pid, node, t, qlen, cands, pk["hops"], pk["t0"])
        return RoutingStep(node_id=node, valid_mask=valid_mask, slot_quality=quality, event_meta=meta,
                           delay_ms=0.0, energy_drop_j=0.0,
                           congested_per_slot=cong, cand_feats=cand_feats,
                           next_cand_feats=(torch.zeros(K, self.n_feats) if cand_feats is not None else None),
                           next_cand_mask=(torch.zeros(K) if cand_feats is not None else None), critical=critical)

    # ------------------------------------------------------------ apply an action (transmit)
    def apply_action(self, step: RoutingStep, action: int):
        p = self._pending
        node, v, t = p.node, p.cands[action], p.t
        ns = self.nodes[node]
        d = max(1.0, self.dist(node, v))
        prr = self.prr[(node, v)]
        start = max(t, self.busy_until[node])
        service, e_tx, e_rx, ok = 0.0, 0.0, 0.0, False
        for att in range(MAX_TRIES):
            service += T_ATT_S + BACKOFF_S * _u(self.seed, p.pid, p.hops, att, 1)
            e_tx += tx_energy_j(PAYLOAD_BITS, d)
            target_alive = (v == self.gw) or self.alive[v]
            if target_alive:
                e_rx += rx_energy_j(PAYLOAD_BITS)
            if target_alive and _u(self.seed, p.pid, p.hops, att, 2) < prr:
                ok = True
                break
        done = start + service
        tries = att + 1
        e_old = self.etx_est.get((node, v), 2.0)
        self.etx_est[(node, v)] = 0.8 * e_old + 0.2 * (tries if ok else MAX_TRIES + 1)
        self.busy_until[node] = done
        self.dep[node].append(done)
        hop_delay_ms = (done - t) * 1000.0
        ns.avg_delay = 0.9 * ns.avg_delay + 0.1 * hop_delay_ms
        ns.avg_buffer = 0.9 * ns.avg_buffer + 0.1 * (p.qlen / QCAP)
        # MAC-layer service delay of THIS link (send -> ACK), measured locally: a per-link EWMA (not a one-way delay)
        self.link_delay[(node, v)] = 0.8 * self.link_delay.get((node, v), 15.0) + 0.2 * (service * 1000.0)
        q_after = min(1.0, (p.qlen + 1) / QCAP)
        if self.sdn is not None:
            if self.sdn_push_interval_s > 0:
                self._sdn_report(node, q_after, t)               # event-triggered, charged
            else:
                self.sdn.update_buffer_state(node, q_after)      # v9: instantaneous, uncharged global view
        if (self.beacon_trigger and self.beacon_interval_s > 0 and "queue" in self.beacon_fields
                and abs(q_after - self.beacon_tab[node][0]) >= self.beacon_trigger_thr
                and t - self._last_beacon_t.get(node, -1e9) >= BEACON_MIN_GAP_S and self.alive[node]):
            self._send_beacon(node, t, triggered=True)
        self.energy_data_j += e_tx + e_rx
        self.charge_energy(node, e_tx, overhead=False)
        if v != self.gw:
            self.charge_energy(v, e_rx, overhead=False)
        pk = self.pkts[p.pid]
        pk["hops"] += 1
        if v in pk["path"]:
            self.loop_events += 1                                # never happens with the hop-gradient rule; audited anyway
        pk["path"].append(v)
        if ok:
            if v == self.gw:
                for st in (self.tot, self.ep):
                    st["deliv"] += 1
                    st["e2e"].append((done - pk["t0"]) * 1000.0)
                    st["hops"].append(pk["hops"])
                    st["bits"] += PAYLOAD_BITS
                del self.pkts[p.pid]
            else:
                self._seq += 1
                heapq.heappush(self.heap, (done, self._seq, p.pid, v))
        else:
            self._drop("d_link", p.pid)
        step.delay_ms = hop_delay_ms
        step.energy_drop_j = e_tx + e_rx
        self._last_outcome = ok
        # ---- s' for the Bellman target: the candidate rows the NEXT hop will see (terminal if delivered / dropped) ----
        self._last_route_failure = False
        nc = []
        if ok and v != self.gw:
            nc = self._candidates(v, pk["path"]) if (self.alive[v] and pk["hops"] < TTL) else []
            # ROUTE FAILURE: the packet was handed to a node that has no way forward (no loop-free neighbour left / TTL) -> it is lost
            self._last_route_failure = not nc
        if step.cand_feats is not None and ok and v != self.gw and self.alive[v] and pk["hops"] < TTL:
            if nc:
                step.next_cand_feats = self._cand_rows(v, nc)
                step.next_cand_mask = torch.tensor([1.0] * len(nc) + [0.0] * (self.max_cands - len(nc)))
        # a hop failure after all MAC attempts is a dropped packet / link failure -> flagged for the critical-event rule
        self._last_hop_failed = not ok
        self._last_qv = (0.0 if v == self.gw else self._queue_frac(v, t))
        return ok

    def reward_for_action(self, step: RoutingStep, action: int) -> float:
        ok = self.apply_action(step, action)
        return compute_reward(delivered=ok and not self._last_route_failure, delay_ms=step.delay_ms,
                              energy_drop_j=step.energy_drop_j * ENERGY_REWARD_SCALE,
                              congested=bool(step.congested_per_slot[action]), weights=self.reward_weights,
                              delay_max_ms=DELAY_MAX_MS,
                              congestion_level=(self._last_qv if self.cont_congestion else None))

    def delivered_for_action(self, step: RoutingStep, action: int) -> bool:
        return self._last_outcome        # hop success of the action just applied

    # ------------------------------------------------------------ packet-level statistics
    @staticmethod
    def _fin(st, t_end, alive, n):
        import numpy as np
        done = st["deliv"] + st["d_queue"] + st["d_link"] + st["d_dead"] + st["d_noroute"] + st["d_ttl"]
        span = max(1e-9, t_end - st["t_start"])
        e = st["e2e"]
        return dict(pkt_generated=st["gen"], pkt_delivered=st["deliv"], pkt_dropped=done - st["deliv"],
                    pkt_drop_queue=st["d_queue"], pkt_drop_link=st["d_link"],
                    pkt_drop_dead=st["d_dead"] + st["d_noroute"], pkt_drop_ttl=st["d_ttl"],
                    pkt_pdr=(st["deliv"] / done) if done else float("nan"),
                    pkt_e2e_delay_ms=float(np.mean(e)) if e else float("nan"),
                    pkt_e2e_p95_ms=float(np.percentile(e, 95)) if e else float("nan"),
                    pkt_hops_mean=float(np.mean(st["hops"])) if st["hops"] else float("nan"),
                    pkt_throughput_kbps=st["bits"] / span / 1000.0, pkt_alive_nodes=alive, pkt_sim_time_s=span)

    def pop_episode_packet_stats(self):
        s = self._fin(self.ep, self.time, self.n_alive(), self.n_nodes)
        self.ep_history.append(self.ep)
        self.ep = self._new_stats()
        return s

    def packet_summary(self, last_k=10):
        import numpy as np
        s = self._fin(self.tot, self.time, self.n_alive(), self.n_nodes)
        hist = self.ep_history[-last_k:]
        if hist:
            agg = self._new_stats()
            agg["t_start"] = hist[0]["t_start"]
            for h in hist:
                for k in ("gen", "deliv", "d_queue", "d_link", "d_dead", "d_noroute", "d_ttl", "bits"):
                    agg[k] += h[k]
                agg["e2e"] += h["e2e"]
                agg["hops"] += h["hops"]
            lk = self._fin(agg, self.time, self.n_alive(), self.n_nodes)
            for k in ("pkt_pdr", "pkt_e2e_delay_ms", "pkt_e2e_p95_ms", "pkt_throughput_kbps", "pkt_hops_mean"):
                s[k + "_last10"] = lk[k]
        fr = np.array([ns.energy_j / ns.energy_max_j for ns in self.nodes])
        s.update(pkt_first_death_s=(-1.0 if self.first_death_t is None else float(self.first_death_t)),
                 pkt_dead_nodes=int(self.n_nodes - self.n_alive()),
                 pkt_energy_data_j=self.energy_data_j, pkt_energy_overhead_j=self.energy_overhead_j,
                 pkt_energy_beacon_j=self.e_beacon_base_j + self.e_beacon_meta_j,
                 pkt_energy_beacon_meta_j=self.e_beacon_meta_j,
                 pkt_energy_sdnctl_j=self.e_sdnctl_j,
                 pkt_beacons=self.beacon_n, pkt_beacons_triggered=self.beacon_trig_n,
                 pkt_beacon_bytes=self.beacon_bytes_base + self.beacon_bytes_meta,
                 pkt_beacon_meta_bytes=self.beacon_bytes_meta,
                 pkt_loop_events=self.loop_events, pkt_sdn_reports=self.sdn_report_n, pkt_sdn_pushes=self.sdn_push_n,
                 pkt_sdnctl_bytes=self.sdn_report_bytes + self.sdn_push_bytes,
                 pkt_energy_total_j=(self.energy_data_j + self.energy_overhead_j + self.e_beacon_base_j
                                     + self.e_beacon_meta_j + self.e_sdnctl_j),
                 pkt_energy_per_delivered_mj=(1000.0 * (self.energy_data_j + self.energy_overhead_j + self.e_beacon_base_j
                                              + self.e_beacon_meta_j + self.e_sdnctl_j) / max(1, self.tot["deliv"])),
                 pkt_energy_jain=float(fr.sum() ** 2 / (len(fr) * np.sum(fr ** 2) + 1e-12)),
                 pkt_active_sources=len(self.active))
        return s


# ====================================================================== baseline policies
def baseline_action(name, env: PacketRoutingEnv, step: RoutingStep, rng: random.Random) -> int:
    p = env._pending
    c, node = p.cands, p.node
    if name == "geographic":                       # most geographic progress toward the gateway
        return min(range(len(c)), key=lambda i: env.dist(c[i], env.gw))
    if name == "best_link":                        # strongest link among progress neighbours
        return max(range(len(c)), key=lambda i: env.prr[(node, c[i])])
    if name == "hopcount":                         # static min-hop route (OLSR hop metric), ties -> lowest id
        return min(range(len(c)), key=lambda i: (env.hops[c[i]], c[i]))
    if name == "etx_shortest":                     # static ETX-shortest path (OLSR-ETX style)
        return min(range(len(c)), key=lambda i: 1.0 / max(0.05, env.prr[(node, c[i])]) + env.path_etx.get(c[i], 1e9))
    if name == "energy_aware":                     # residual-energy-weighted ETX progress (energy-aware routing baseline)
        def score(i):
            v = c[i]
            e = 1.0 if v == env.gw else env.nodes[v].energy_j / env.nodes[v].energy_max_j
            return (0.15 + e) / (1.0 / max(0.05, env.prr[(node, v)]) + env.path_etx.get(v, 1e9))
        return max(range(len(c)), key=score)
    if name == "aodv_like":                        # min-hop route chosen by on-demand discovery (see _aodv_discovery)
        return min(range(len(c)), key=lambda i: (env.hops[c[i]], 1.0 / max(0.05, env.prr[(node, c[i])]), c[i]))
    if name == "random":
        return rng.randrange(len(c))
    raise ValueError(name)


E_OP_J = 1e-9                  # ASSUMED energy per MAC / instruction on a small MCU (modelled, not measured) - same value as hierarchical_train
BASELINE_OPS_PER_DECISION = 20   # modelled instructions of a non-learning next-hop choice (arg-min over <= K candidates)
BASELINES = ["aodv_like", "etx_shortest", "energy_aware", "hopcount", "geographic", "best_link", "random"]
AODV_RREQ_B, AODV_RREP_B = 24, 20          # RREQ flood packet / per-hop RREP bytes
AODV_ROUTE_LIFETIME_S = 3.0                # sim-seconds a discovered route stays valid


def _aodv_discovery(env: PacketRoutingEnv, src: int):
    """On-demand route discovery overhead of an AODV-style protocol: the RREQ is re-broadcast ONCE by every alive node
    (TX at the farthest neighbour, RX at every alive neighbour) and the RREP travels back along the min-hop path.
    Counted in the same first-order radio model and charged to the batteries (like every other control message)."""
    e_tot, n_b = 0.0, 0
    for i in range(env.n_nodes):
        if env.alive[i]:
            e, _ = env._bcast_energy(i, AODV_RREQ_B)
            e_tot += e
            n_b += AODV_RREQ_B
    u = src
    for _ in range(TTL):
        c = [v for v in env.nbrs[u] if env.hops.get(v, 99) < env.hops[u]]
        if not c:
            break
        v = min(c, key=lambda x: (env.hops[x], x))
        d = max(1.0, env.dist(u, v))
        e = tx_energy_j(8 * AODV_RREP_B, d) + rx_energy_j(8 * AODV_RREP_B)
        env.charge_energy(u, tx_energy_j(8 * AODV_RREP_B, d), overhead=False)
        if v != env.gw:
            env.charge_energy(v, rx_energy_j(8 * AODV_RREP_B), overhead=False)
        e_tot += e
        n_b += AODV_RREP_B
        if v == env.gw:
            break
        u = v
    env.e_sdnctl_j += e_tot          # reported with the other routing-control energy
    env.sdn_push_bytes += n_b
    return e_tot


def run_packet_baseline(policy, n_nodes=60, traffic_load="medium", seed=0, episodes=40, steps_per_episode=200,
                        energy_max_j=1.0, phase="study_packet", extra_tag=None, base_dir=None, **env_kw):
    """Non-learning baseline in the SAME packet environment (no experience/model traffic).  env_kw: beacon model etc.
    (the baselines pay the SAME base routing beacon as the learned methods; only the metadata bytes are RA-HFRL-specific)."""
    from ra_hfrl_logger import RunLogger
    log = RunLogger(phase=phase, seed=seed, extra_tag=extra_tag or policy, base_dir=base_dir,
                    config=dict(policy=policy, n_nodes=n_nodes, traffic_load=traffic_load, episodes=episodes,
                                steps_per_episode=steps_per_episode, energy_max_j=energy_max_j, env_backend="packet"))
    env_kw = dict(env_kw)
    env_kw["beacon_fields"] = ()                 # non-learning routing needs no neighbour metadata
    env = PacketRoutingEnv(n_nodes=n_nodes, traffic_load=traffic_load, seed=seed, energy_max_j=energy_max_j, **env_kw)
    rng = random.Random(seed + 4242)
    rewards = []
    n_dec = 0
    route_until = {}                             # AODV-like: source -> time its discovered route expires
    for ep in range(episodes):
        env.reset_episode()
        r_sum = 0.0
        for _ in range(steps_per_episode):
            st = env.step()
            if policy == "aodv_like" and env._pending.hops == 0 and env.time >= route_until.get(env._pending.node, -1.0):
                _aodv_discovery(env, env._pending.node)
                route_until[env._pending.node] = env.time + AODV_ROUTE_LIFETIME_S
            r_sum += env.reward_for_action(st, baseline_action(policy, env, st, rng))
            n_dec += 1
        ps = env.pop_episode_packet_stats()
        rewards.append(r_sum / steps_per_episode)
        log.log_row("episode_metrics", dict(episode=ep, mean_reward=round(rewards[-1], 5), **{k: round(v, 5) if isinstance(v, float) else v for k, v in ps.items()}))
    summ = dict(policy=policy, pipeline_mode="n/a", use_sdn=False, use_cmi=False, use_td_error=False,
                final_reward=rewards[-1], mean_reward_last10=float(sum(rewards[-10:]) / len(rewards[-10:])),
                **env.packet_summary())
    # same overhead keys as the learned runs, so tables / Pareto analysis can compare every method (baselines: no learning traffic)
    summ.update(total_ctrl_all_bytes=summ.get("pkt_beacon_bytes", 0) + summ.get("pkt_sdnctl_bytes", 0),
                beacon_bytes=summ.get("pkt_beacon_bytes", 0), fl_total_bytes=0,
                total_comm_energy_all_j=summ.get("pkt_energy_beacon_j", 0.0) + summ.get("pkt_energy_sdnctl_j", 0.0),
                # non-learning forwarding still computes (table look-up / arg-min over the candidates): modelled at BASELINE_OPS_PER_DECISION
                compute_energy_all_j=n_dec * BASELINE_OPS_PER_DECISION * E_OP_J, energy_inference_j=n_dec * BASELINE_OPS_PER_DECISION * E_OP_J,
                energy_training_j=0.0, energy_filter_j=0.0, energy_member_to_ch_j=0.0, energy_fl_models_j=0.0, energy_sdn_health_j=0.0,
                energy_data_j=summ.get("pkt_energy_data_j", 0.0), energy_beacon_j=summ.get("pkt_energy_beacon_j", 0.0),
                energy_routing_ctrl_j=summ.get("pkt_energy_sdnctl_j", 0.0))
    summ["total_energy_all_j"] = summ["pkt_energy_total_j"] + summ["compute_energy_all_j"]
    log.finish(summ)
    print(f"[{phase}] {policy} seed={seed} pkt_pdr={summ['pkt_pdr']:.3f} e2e={summ['pkt_e2e_delay_ms']:.1f}ms")
    return summ

"""
RA-HFRL — SDN-assisted resource-aware tiering (Phase A of the architecture)

TIER RULE (exactly as specified):
    Tier 1 (Cluster Head)  if  E_res > 70%  AND  C_load < 40%
    Tier 2 (Member Node)   otherwise

IMPORTANT: the number of Cluster Heads is NOT fixed. It varies every
retier() call depending on how many nodes actually satisfy both
thresholds that round - could be 3, could be 20, could (rarely) be 0.
An earlier version of this file used a fixed "top 20% by score" rule
instead, which silently ignored the threshold condition. Fixed here.

FALLBACK (what happens if ZERO nodes qualify): rather than let the
network have no Cluster Heads at all (which would break routing
entirely), the controller falls back to keeping the PREVIOUS round's
Cluster Heads if any existed, or - only on the very first round with no
history - electing the single healthiest node as an emergency CH. Every
fallback use is logged (see `fallback_log`) so you can report how often
it happened.

HANDOVER: every retier() call compares the new Cluster Head set to the
previous one and records who stepped down (energy/CPU dropped below
threshold) and who got newly elected. See `handover_log` - this is what
lets you show "how does the CH hand over when energy is low."

HONESTY NOTE: this implements the SDN control-plane DECISION LOGIC
(centralized, periodic tiering) in plain Python, not real Ryu/OpenFlow
over an actual/emulated switch fabric. See ryu/README.md if you need a
real OpenFlow deployment for your thesis.

BUGFIX (RSSI-based cluster formation, Eq. 2): Tier-2 (Member Node)
clustering used to assign each member to its geometrically NEAREST
Cluster Head by raw Euclidean distance - a reasonable proxy (RSSI
generally does fall off with distance) but not a literal implementation
of the doc's `CH_selected = arg max { RSSI_j } for all j in Tier 1`.
Now `_rssi_dbm_between()` derives a simulated RSSI reading via a
standard log-distance path-loss model (RSSI falls off as
-10*n*log10(d), n=2.7, plus Gaussian shadowing noise) - genuinely the
only honest way to produce an RSSI figure in a simulator with no real
radio layer, since RSSI has no meaning independent of physical distance.
Member-to-CH assignment now literally computes RSSI to every Tier-1
candidate and takes arg max over those RSSI values, not the distances
directly. With shadowing noise included, this is no longer numerically
identical to nearest-by-distance either - the noise occasionally
flips which CH "wins" for a node near the midpoint between two CHs,
same as a real fading channel would.

BUGFIX (Congestion_Bit, Section 0 "Network Myopia" fix): the doc is
explicit that C = 1 if next-hop Buffer > 80% else 0 is set by the SDN
Controller SPECIFICALLY BECAUSE it has the global view across every
node - a routing decision at one node can be informed by another node's
buffer state, which no single node could see on its own. That mechanism
didn't exist anywhere in this file before: `sim_env.py` used to draw an
independent random `congested` flag FIRST and generate buffer occupancy
FROM it - backwards from the doc, and entirely local, with nothing tying
it to any global view or to actual next-hop buffer occupancy at all.
Now `update_buffer_state()`/`congestion_bit()` (below) form the SDN's
actual global view: every node reports its buffer occupancy in as
events happen, and congestion_bit() answers "is buffer > 80%?" for any
node id using ONLY that centrally-collected state. `sim_env.py` now
queries this per actual candidate next-hop node before computing reward
- and in the "without SDN" condition (self.sdn is None), there IS no
global view, so the deciding node genuinely can only see its own
buffer, not the true next-hop's - a worse, myopic estimate, which is
exactly the failure mode this section of the doc describes and gives
you a real, causal reason SDN should measurably help.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional


@dataclass
class NodeHealth:
    node_id: int
    energy_frac: float   # 0-1, current energy / max energy
    cpu_load: float      # 0-1, simulated CPU utilization (lower is healthier)
    ram_load: float       # 0-1, simulated RAM utilization (not part of the
                           # Tier 1 rule, kept only for tie-breaking score)

    def score(self, w_energy=0.6, w_cpu=0.3, w_ram=0.1) -> float:
        """Used only to rank among nodes that already qualify (tie-break /
        pick the emergency fallback CH), NOT to decide who qualifies."""
        return (w_energy * self.energy_frac
                + w_cpu * (1.0 - self.cpu_load)
                + w_ram * (1.0 - self.ram_load))


class SDNController:
    def __init__(self, n_nodes: int, seed: int = 0, area_size: float = 400.0,
                 energy_threshold: float = 0.70, cpu_threshold: float = 0.40,
                 congestion_threshold: float = 0.80,
                 selection_mode: str = "threshold", max_chs: Optional[int] = None,
                 hysteresis: float = 0.0, incumbent_bonus: float = 0.0):
        """
        energy_threshold: E_res must be STRICTLY GREATER than this (0.70 = 70%)
        cpu_threshold:    C_load must be STRICTLY LESS than this (0.40 = 40%)
        congestion_threshold: Congestion_Bit is 1 if a node's buffer occupancy
            is STRICTLY GREATER than this (0.80 = 80%), per the doc's
            Section 0 "Network Myopia" fix: C = 1 if Buffer > 80% else 0.
        """
        # ---- CH SELECTION STUDY (new). Default "threshold" is the original rule
        # and consumes the RNG exactly as before (results stay reproducible).
        #   threshold         : every node with E>70% and CPU<40% is a CH (original; K varies)
        #   threshold_capped  : same eligibility, but keep only the best `max_chs` by health score
        #   random_capped     : `max_chs` nodes chosen at random, ignoring resources (control)
        #   energy_only_capped: the `max_chs` nodes with the most residual energy (ignores CPU/links)
        #   link_aware        : eligibility + health score + connectivity + spatial spread,
        #                       `max_chs` heads (resource- AND link/connectivity-aware)
        if selection_mode not in ("threshold", "threshold_capped", "random_capped", "link_aware", "energy_only_capped"):
            raise ValueError(f"unknown selection_mode {selection_mode!r}")
        if selection_mode != "threshold" and not max_chs:
            raise ValueError(f"selection_mode={selection_mode!r} needs max_chs")
        self.selection_mode = selection_mode
        self.max_chs = max_chs
        # v10 (guideline Bottleneck "CH Handover"): HYSTERESIS - a sitting Cluster Head is kept while its
        # energy stays above (threshold - hysteresis) and CPU below (threshold + hysteresis), and in the
        # link-aware score an incumbent gets `incumbent_bonus`; both stop CHs flickering in/out of the
        # role (every handover = control traffic + a model hand-over).  0.0 = original v9 behaviour.
        self.hysteresis = float(hysteresis)
        self.incumbent_bonus = float(incumbent_bonus)
        self.area_size = area_size
        self._sel_rng = random.Random(seed * 7919 + 13)   # separate stream
        self.last_n_eligible = 0
        self.n_nodes = n_nodes
        self.energy_threshold = energy_threshold
        self.cpu_threshold = cpu_threshold
        self.rng = random.Random(seed)
        self.positions = {
            i: (self.rng.uniform(0, area_size), self.rng.uniform(0, area_size))
            for i in range(n_nodes)
        }
        self._cpu_base = {i: self.rng.uniform(0.1, 0.6) for i in range(n_nodes)}
        self._ram_base = {i: self.rng.uniform(0.1, 0.6) for i in range(n_nodes)}

        self.cluster_heads: set[int] = set()
        self.member_of: dict[int, int] = {}
        self.last_health: dict[int, NodeHealth] = {}
        self.handover_log: list[dict] = []
        self.fallback_log: list[dict] = []
        # BUGFIX (Congestion_Bit, Section 0 "Network Myopia" fix): the doc
        # is explicit that C = 1 if next-hop Buffer > 80% else 0 is set by
        # the SDN Controller, BECAUSE it has the global view across every
        # node - that's the entire point of the mechanism (a routing
        # decision made by one node can be informed by another node's
        # buffer state, which no single node could see on its own). This
        # dict IS that global view: every node reports its current buffer
        # occupancy in via update_buffer_state() as events happen, and
        # congestion_bit() answers the doc's exact question for any node
        # id, using ONLY this centrally-collected state - never a local
        # guess. Starts empty (no reports yet); congestion_bit() treats an
        # unseen node as not-yet-congested (0) rather than raising, since
        # a real controller wouldn't have data on a node it hasn't heard
        # from yet either.
        self.global_buffer_state: dict[int, float] = {}
        self.congestion_threshold = congestion_threshold

    def _distance(self, a: int, b: int) -> float:
        xa, ya = self.positions[a]
        xb, yb = self.positions[b]
        return ((xa - xb) ** 2 + (ya - yb) ** 2) ** 0.5

    def _rssi_dbm_between(self, a: int, b: int, ref_distance: float = 1.0,
                           ref_rssi_dbm: float = -30.0, path_loss_exp: float = 2.7,
                           shadow_std_db: float = 4.0) -> float:
        """
        Simulated RSSI reading between two nodes via a standard
        log-distance path-loss model:
            RSSI(d) = ref_rssi_dbm - 10*path_loss_exp*log10(d/ref_distance) + shadowing
        This is the actual signal used by Eq. 2's CH_selected = arg max{RSSI_j}
        below - RSSI can only ever be simulated as a function of distance
        (there's no real radio here), so this makes that derivation
        explicit and adds Gaussian shadowing noise so it isn't just a
        relabeled distance (a real fading channel would also occasionally
        make a slightly-farther CH read stronger than a slightly-closer one).
        """
        d = max(self._distance(a, b), ref_distance)
        path_loss_db = 10.0 * path_loss_exp * math.log10(d / ref_distance)
        shadowing = self.rng.gauss(0.0, shadow_std_db)
        return ref_rssi_dbm - path_loss_db + shadowing

    def update_buffer_state(self, node_id: int, buffer_occ: float) -> None:
        """
        A node reports its current buffer occupancy (0-1 ratio) in to the
        SDN Controller's GLOBAL view. This is what makes congestion_bit()
        below a genuine "global-to-local" signal per the doc's Section 0
        "Network Myopia" fix, rather than a node guessing its own state -
        the controller accumulates reports from every node in the network
        (called every event in sim_env.py, mirroring how energy_frac
        already feeds the tiering logic in retier()) and answers queries
        from THIS centrally-held state, not from whatever node happens to
        be asking.
        """
        self.global_buffer_state[node_id] = max(0.0, min(1.0, buffer_occ))

    def congestion_bit(self, node_id: int) -> bool:
        """
        Eq. (Section 0, "Network Myopia" fix): C = 1 if Buffer > 80% else 0.
        Answered from the SDN Controller's GLOBAL view
        (self.global_buffer_state), not from local information the asking
        node has access to on its own - this is the entire mechanism the
        doc describes: a node deciding whether to route through some
        OTHER node can know that other node is congested only because the
        SDN Controller has visibility no single node has by itself.
        Unseen nodes (no report received yet) are treated as
        not-congested (0) - a real controller has no evidence to say
        otherwise either.
        """
        return self.global_buffer_state.get(node_id, 0.0) > self.congestion_threshold

    def retier(self, energy_frac_by_node: dict[int, float], episode: Optional[int] = None) -> dict:
        """Re-run tiering using the real E_res>70% AND C_load<40% rule.
        Returns a small dict summary (n_cluster_heads, fallback_used)."""
        healths = {}
        for i in range(self.n_nodes):
            # small jitter around each node's baseline CPU/RAM load - NOT
            # large noise, since large per-round jitter causes nodes right
            # at the 40% CPU threshold to flicker in/out of eligibility
            # purely from randomness rather than real load changes,
            # producing spurious handover churn unrelated to actual energy
            # dynamics (confirmed in testing: +/-0.1 jitter produced 30-50
            # handovers per episode from noise alone).
            cpu = min(1.0, max(0.0, self._cpu_base[i] + self.rng.uniform(-0.03, 0.03)))
            ram = min(1.0, max(0.0, self._ram_base[i] + self.rng.uniform(-0.03, 0.03)))
            healths[i] = NodeHealth(i, energy_frac_by_node.get(i, 1.0), cpu, ram)
        self.last_health = healths

        qualifying = {i for i, h in healths.items()
                      if h.energy_frac > self.energy_threshold and h.cpu_load < self.cpu_threshold}

        if self.hysteresis > 0 and self.cluster_heads:
            qualifying |= {i for i in self.cluster_heads
                           if healths[i].energy_frac > self.energy_threshold - self.hysteresis
                           and healths[i].cpu_load < self.cpu_threshold + self.hysteresis}
        self.last_n_eligible = len(qualifying)
        fallback_used = None
        if not qualifying:
            if self.cluster_heads:
                # keep previous round's CHs rather than lose all routing structure
                qualifying = set(self.cluster_heads)
                fallback_used = "kept_previous_chs"
            else:
                # very first round with nobody qualifying: emergency single CH
                best = max(healths.values(), key=lambda h: h.score())
                qualifying = {best.node_id}
                fallback_used = "emergency_single_ch"
            self.fallback_log.append({"episode": episode, "reason": fallback_used,
                                       "n_qualifying_before_fallback": 0})

        qualifying = self._apply_selection(qualifying, healths)
        new_chs = qualifying
        stepped_down = self.cluster_heads - new_chs
        newly_elected = new_chs - self.cluster_heads
        for nid in stepped_down:
            h = healths.get(nid)
            self.handover_log.append({
                "episode": episode, "node_id": nid, "event": "stepped_down",
                "energy_frac": h.energy_frac if h else None,
                "cpu_load": h.cpu_load if h else None,
            })
        for nid in newly_elected:
            h = healths.get(nid)
            self.handover_log.append({
                "episode": episode, "node_id": nid, "event": "elected",
                "energy_frac": h.energy_frac if h else None,
                "cpu_load": h.cpu_load if h else None,
            })

        self.cluster_heads = new_chs
        self.member_of = {}
        for i in range(self.n_nodes):
            if i in self.cluster_heads:
                continue
            # Eq. 2: CH_selected = arg max { RSSI_j } for all j in Tier 1
            best_ch, best_rssi = None, float("-inf")
            for ch in self.cluster_heads:
                rssi = self._rssi_dbm_between(i, ch)
                if rssi > best_rssi:
                    best_ch, best_rssi = ch, rssi
            self.member_of[i] = best_ch

        return {"n_cluster_heads": len(self.cluster_heads), "fallback_used": fallback_used,
                "n_handovers_this_round": len(stepped_down) + len(newly_elected)}

    def _apply_selection(self, qualifying: set, healths: dict) -> set:
        mode, K = self.selection_mode, self.max_chs
        if mode == "threshold" or not K:
            return qualifying
        K = max(1, min(int(K), self.n_nodes))
        if mode == "threshold_capped":
            if len(qualifying) <= K:
                return qualifying
            return set(sorted(qualifying, key=lambda i: -healths[i].score())[:K])
        if mode == "energy_only_capped":
            return set(sorted(range(self.n_nodes), key=lambda i: -healths[i].energy_frac)[:K])
        if mode == "random_capped":
            return set(self._sel_rng.sample(range(self.n_nodes), K))
        # link_aware: eligible nodes first (topped up with the healthiest others if fewer than K)
        pool = set(qualifying)
        if len(pool) < K:
            rest = sorted((i for i in range(self.n_nodes) if i not in pool),
                          key=lambda i: -healths[i].score())
            pool |= set(rest[:K - len(pool)])
        diag = self.area_size * math.sqrt(2.0)
        conn = {}
        for i in pool:
            ds = sorted(self._distance(i, j) for j in range(self.n_nodes) if j != i)[:5]
            conn[i] = 1.0 - min(1.0, (sum(ds) / max(1, len(ds))) / (diag / 4.0))
        chosen, cand = [], list(pool)
        while len(chosen) < K and cand:
            def sc(i):
                spread = 1.0 if not chosen else min(self._distance(i, c) for c in chosen) / diag
                h = healths[i]
                return (0.35 * h.energy_frac + 0.15 * (1.0 - h.cpu_load)
                        + 0.25 * conn[i] + 0.25 * min(1.0, spread * 3.0)
                        + (self.incumbent_bonus if i in self.cluster_heads else 0.0))
            best = max(cand, key=sc)
            chosen.append(best)
            cand.remove(best)
        return set(chosen)

    def is_cluster_head(self, node_id: int) -> bool:
        return node_id in self.cluster_heads

    def cluster_head_of(self, node_id: int) -> Optional[int]:
        if node_id in self.cluster_heads:
            return node_id
        return self.member_of.get(node_id)

    def cluster_sizes(self) -> dict[int, int]:
        sizes = {ch: 1 for ch in self.cluster_heads}
        for member, ch in self.member_of.items():
            sizes[ch] = sizes.get(ch, 0) + 1
        return sizes

    def clusters_dict(self) -> dict[int, list[int]]:
        """CH id -> list of its member node ids (CH itself included first).
        Used directly by the cluster-map visualization."""
        out = {ch: [ch] for ch in self.cluster_heads}
        for member, ch in self.member_of.items():
            out[ch].append(member)
        return out


if __name__ == "__main__":
    ctrl = SDNController(n_nodes=60, seed=1)
    # round 1: everyone at full energy, low-to-moderate cpu -> some qualify
    r1 = ctrl.retier(energy_frac_by_node={i: 1.0 for i in range(60)}, episode=0)
    print(f"Round 1: {r1}")
    print(f"  Cluster Heads: {sorted(ctrl.cluster_heads)}")
    print(f"  Cluster sizes: {ctrl.cluster_sizes()}")

    # round 2: drain everyone below 70% -> forces the fallback path
    r2 = ctrl.retier(energy_frac_by_node={i: 0.5 for i in range(60)}, episode=1)
    print(f"\nRound 2 (all nodes drained below 70%): {r2}")
    print(f"  Cluster Heads: {sorted(ctrl.cluster_heads)}")
    print(f"  Handover log: {ctrl.handover_log}")

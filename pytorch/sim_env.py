"""
RA-HFRL - shared data structures of the packet-level simulator (pytorch/packet_env.py).

(Only the two small dataclasses that packet_env.py and hierarchical_train.py share live here.)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cmi_filter import RoutingEvent


@dataclass
class _NodeState:
    avg_buffer: float = 0.2
    avg_delay: float = 40.0        # ms
    energy_j: float = 3.0          # residual energy (J)
    energy_max_j: float = 3.0


@dataclass
class RoutingStep:
    """One routing decision of one node (what the DQN sees and what the CMI / TD-error stages need)."""
    node_id: int                 # which node generated this event (routes the record to the right Cluster Head)
    valid_mask: torch.Tensor     # (K,) which neighbour slots are real
    slot_quality: list           # (K,) per-slot link packet-reception ratio
    event_meta: RoutingEvent     # metadata for the CMI filter
    delay_ms: float              # this decision's measured hop delay, for the reward
    energy_drop_j: float         # this decision's measured radio energy, for the reward
    congested_per_slot: list     # (K,) bool, next-hop queue > 80 % for each candidate
    cand_feats: object = None        # (K, F) per-candidate feature rows for the shared 6-16-1 CandidateDQN
    next_cand_feats: object = None   # (K, F) candidate rows of the NEXT hop (s'); zeros if terminal
    next_cand_mask: object = None    # (K,)  valid candidates at s' (all 0 = terminal: delivered / dropped)
    critical: bool = False           # env-level critical event (a forwarding candidate disappeared)

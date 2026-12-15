"""
RA-HFRL - shared candidate DQN (6 -> 16 -> 1) and the helpers around it.

ONE small network f scores EACH forwarding candidate (neighbour) from its own feature row

    x_i = [Q_i, E_i, ETX_i, D_i, E_own, H_i]            (all clipped to [0,1], FIXED physical ranges)

with the SAME weights for every neighbour, so the model stays tiny (129 parameters for 6 inputs / 16 hidden units),
the number of neighbours is free, and a routing decision is  a* = argmax_{i in valid} f(x_i).
Invalid slots (fewer real neighbours than K) are masked with -inf before the arg-max.

Where every input comes from (guideline: reuse the existing beacons, send only what cannot be measured locally):
    Q_i    neighbour queue occupancy      - beacon metadata (1 B)    (cannot be measured locally)
    E_i    neighbour residual energy      - beacon metadata (1 B)    (cannot be measured locally)
    ETX_i  link ETX to the neighbour      - LOCAL (ACK statistics)    0 B
    D_i    link service delay             - LOCAL (send -> ACK)       0 B
    E_own  own residual energy            - LOCAL                     0 B
    H_i    neighbour hop distance to sink - already in the routing/sink-tree beacon header   0 extra B
           (alternative tested in the `features` study: rssi = link quality measured locally from received frames)
"""

import torch
import torch.nn as nn

# RL discount factor (independent of the reward weight called gamma_r in rewards.py).
# TD error:  delta = | R + gamma * max_{a' valid} Q_target(s', a') - Q(s, a) |   (0 on terminal transitions);
# hierarchical_train.py uses masked_max_q_batch() below for the bootstrapped target.
GAMMA = 0.95


def masked_action_select(q_values: torch.Tensor, valid_mask: torch.Tensor) -> int:
    """
    Pick the best action, ignoring neighbor slots that don't correspond
    to a real, currently-reachable neighbor.

    q_values:   shape (K,), one Q-value per candidate slot
    valid_mask: shape (K,), 1 if that slot is a real neighbor right now, else 0
    """
    if valid_mask.sum() == 0:
        raise ValueError("No valid neighbors — node is isolated, handle upstream "
                          "(e.g. drop packet / trigger re-clustering).")
    masked_q = q_values.clone()
    masked_q[valid_mask == 0] = float("-inf")
    return int(torch.argmax(masked_q).item())


def epsilon_greedy_action(q_values: torch.Tensor, valid_mask: torch.Tensor,
                           epsilon: float, rng) -> int:
    """
    With probability `epsilon`, pick a uniformly random VALID action
    (exploration); otherwise pick the greedy best valid action
    (exploitation) via masked_action_select.

    WHY THIS EXISTS (bug this fixes): with pure greedy selection and no
    exploration at all, a DQN will permanently exploit whichever action
    its untrained random initialization happens to slightly favor.
    Gradient updates only ever touch the Q-value of the action actually
    taken (via .gather() on the chosen action index) - an action that's
    never tried never receives any training signal, so its Q-estimate
    never improves and it can never be "discovered" as better even if it
    truly is. Confirmed directly: a real training run got permanently
    stuck choosing the same single action on every step, identically
    across every ablation condition regardless of training data, because
    greedy-only selection from an untrained network locked in that one
    choice from literally the very first forward pass, before any
    training had even happened.

    rng: pass a seeded random.Random instance (e.g. the environment's own
    self.rng) so exploration choices stay reproducible under a fixed seed,
    consistent with every other stochastic element in this project.
    """
    if rng.random() < epsilon:
        valid_indices = [i for i in range(len(valid_mask)) if valid_mask[i] == 1]
        return rng.choice(valid_indices)
    return masked_action_select(q_values, valid_mask)


def masked_max_q(q_values: torch.Tensor, valid_mask: torch.Tensor) -> float:
    """
    max_a' Q(s', a') restricted to VALID next-hop slots - the bootstrap
    term in Eq. 4's TD-error. Mirrors masked_action_select's masking logic
    exactly (same -inf trick) but returns the max Q-VALUE itself rather
    than the argmax action index.

    If s' happens to have no valid neighbors at all (fully isolated node),
    there is nothing to bootstrap from, so the bootstrap term is treated
    as 0.0 - equivalent to a terminal state with zero future value, rather
    than crashing the training loop over an edge case in a simulated s'.
    """
    if valid_mask.sum() == 0:
        return 0.0
    masked_q = q_values.clone()
    masked_q[valid_mask == 0] = float("-inf")
    return float(torch.max(masked_q).item())


# =====================================================================================
# Shared CANDIDATE-BASED Tiny-DQN  (6 -> 16 -> 1, one network for every neighbour)
# Each neighbour i is scored separately from its OWN feature vector
#       x_i = [Q_i, E_i, ETX_i, D_i, E_own, <extras>]        (all clipped to [0,1], FIXED physical ranges)
# with the SAME weights, so the model stays tiny (129 parameters for 6 inputs, 16 hidden) and the number
# of neighbours is free.  Routing:  a* = argmax_{i in valid} f(x_i).
CAND_BASE_FEATURES = ("queue", "energy", "etx", "delay", "own_energy")     # always present
CAND_EXTRA_FEATURES = ("hop", "pcost", "cong", "rssi")                              # optional 6th(+) input(s)


class CandidateDQN(nn.Module):
    """f: R^F -> R, F = 5 + len(extras).  Default extras=("hop",) -> 6-16-1 = 129 parameters."""

    def __init__(self, n_features: int = 6, n_hidden: int = 16):
        super().__init__()
        self.n_features = n_features
        self.net = nn.Sequential(nn.Linear(n_features, n_hidden), nn.ReLU(), nn.Linear(n_hidden, 1))
        out = self.net[-1]
        nn.init.uniform_(out.weight, -0.05, 0.05)
        nn.init.zeros_(out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., F) -> (...,) one Q-value per candidate row (any number of candidates)."""
        return self.net(x).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def warm_start_candidate_dqn(model: "CandidateDQN", feature_names, steps: int = 400, lr: float = 0.02,
                             seed: int = 12345) -> float:
    """Initialise the (global) model so that, BEFORE any learning, it ranks neighbours by a generic
    hop-cost heuristic (low link ETX, short queue, near the sink).  It is NOT trained on simulator data (random synthetic feature
    vectors only), is applied identically to every learning method (Flat / FedAvg / HierFAVG / RA-HFRL
    all start from this same global model), and the learned part must still improve on it.
    Returns the final fitting loss."""
    g = torch.Generator().manual_seed(seed)
    w = {"queue": 0.6, "etx": 1.0, "hop": 1.0, "pcost": 1.0, "delay": 0.3, "cong": 0.6, "energy": -0.3, "own_energy": 0.0, "rssi": -0.3}
    wv = torch.tensor([w.get(n, 0.0) for n in feature_names], dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss = torch.tensor(0.0)
    for _ in range(steps):
        x = torch.rand(256, len(feature_names), generator=g)
        y = -(x * wv).sum(-1)
        loss = torch.mean((model(x) - y) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.item())


def masked_max_q_batch(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """q, mask: (B, K) -> (B,) max over valid candidates; 0 where a row has no valid candidate (terminal)."""
    neg = torch.full_like(q, float("-inf"))
    m = torch.where(mask > 0, q, neg).max(dim=1).values
    return torch.where(torch.isfinite(m), m, torch.zeros_like(m))


def masked_double_q_batch(q_online: torch.Tensor, q_target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Double-DQN bootstrap: the ONLINE network picks the best valid next-hop candidate, the TARGET network evaluates it
    (van Hasselt et al.).  q_*, mask: (B, K) -> (B,); 0 where a row has no valid candidate (terminal)."""
    neg = torch.full_like(q_online, float("-inf"))
    a = torch.where(mask > 0, q_online, neg).argmax(dim=1, keepdim=True)
    v = q_target.gather(1, a).squeeze(1)
    return torch.where((mask > 0).any(dim=1), v, torch.zeros_like(v))


# model_bytes(): size of one model message for a given parameter count and bytes/parameter
def model_message_bytes(n_params: int, bytes_per_param: int = 4) -> int:
    return int(n_params) * int(bytes_per_param)


if __name__ == "__main__":
    names = ("queue", "energy", "etx", "delay", "own_energy", "hop")
    m = CandidateDQN(len(names))
    warm_start_candidate_dqn(m, names)
    print(f"CandidateDQN parameter count: {m.count_parameters()}")      # 129
    rows = torch.rand(4, len(names))
    q = m(rows)
    print("Q per candidate:", q, "-> action", masked_action_select(q, torch.tensor([1, 0, 1, 1])))

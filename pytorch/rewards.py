"""
RA-HFRL — reward function (Section 16 of the reconstruction spec)

IMPORTANT NAMING NOTE: the reward weights below (alpha, beta, gamma_r, eta)
are completely independent of the RL discount factor `gamma` (0.95) used
in TD-error calculation (see cmi_filter.py / hierarchical_train.py). Do not
confuse `gamma_r` (reward's energy-efficiency weight) with `gamma`
(temporal discount factor) - this was an explicit methodology risk
flagged in the reconstruction spec, hence the deliberately different name.

REWARD FORMULA
    R = alpha * pdr_term - beta * delay_term - gamma_r * energy_term - eta * congestion_term

All four terms are normalized to roughly [0,1] before weighting so the
alpha/beta/gamma_r/eta weights are directly interpretable as relative
importance. Defaults match the methodology doc:
    alpha   = 0.40  (PDR / delivery success weight)
    beta    = 0.30  (delay penalty weight)
    gamma_r = 0.20  (energy-consumption penalty weight)
    eta     = 0.10  (congestion penalty weight)
"""

from dataclasses import dataclass


@dataclass
class RewardWeights:
    alpha: float = 0.40    # PDR / success weight
    beta: float = 0.30     # delay penalty weight
    gamma_r: float = 0.20  # energy penalty weight (NOT the RL discount gamma)
    eta: float = 0.10      # congestion penalty weight

    def __post_init__(self):
        total = self.alpha + self.beta + self.gamma_r + self.eta
        assert abs(total - 1.0) < 1e-6, f"Reward weights must sum to 1.0, got {total}"


def compute_reward(
    delivered: bool,
    delay_ms: float,
    energy_drop_j: float,
    congested: bool,
    weights: RewardWeights = None,
    delay_max_ms: float = 200.0,
    energy_drop_max_j: float = 10.0,
    congestion_level: float = None,
) -> float:
    """
    delivered:       whether this routing decision resulted in successful
                      forward progress toward the destination (proxy for PDR
                      contribution of this single decision)
    delay_ms:        delay incurred by this decision
    energy_drop_j:    energy consumed by this decision
    congested:       whether this decision routed through a congested node
    """
    w = weights or RewardWeights()

    pdr_term = 1.0 if delivered else 0.0
    delay_term = min(1.0, delay_ms / delay_max_ms)
    energy_term = min(1.0, energy_drop_j / energy_drop_max_j)
    # v10 (guideline 6/Problem 2): a binary Buffer>80% flag hides a 79% queue.  When the environment
    # supplies the next hop's queue occupancy (0-1), use it as a CONTINUOUS congestion term instead.
    congestion_term = (min(1.0, max(0.0, congestion_level)) if congestion_level is not None
                       else (1.0 if congested else 0.0))

    reward = (w.alpha * pdr_term
              - w.beta * delay_term
              - w.gamma_r * energy_term
              - w.eta * congestion_term)
    return reward


if __name__ == "__main__":
    w = RewardWeights()
    print("Default reward weights:", w)

    good = compute_reward(delivered=True, delay_ms=10, energy_drop_j=2, congested=False, weights=w)
    bad = compute_reward(delivered=False, delay_ms=180, energy_drop_j=9, congested=True, weights=w)
    print(f"Good decision reward:  {good:.4f}  (expect close to +alpha)")
    print(f"Bad decision reward:   {bad:.4f}  (expect negative)")

"""
RA-HFRL — FedAvg aggregation

Implements the weighted-average model merge used in Phase D:
Member Node -> Cluster Head (local training happens at CH, using
experiences funneled up from its Member Nodes) -> SDN Server (FedAvg
across Cluster Heads) -> broadcast back to all nodes.

This file merges PyTorch state_dicts directly — no Flower/FedML needed,
matches Part 2 Step 10 of the guideline.
"""

import copy
import torch


def fedavg(state_dicts: list[dict], sample_counts: list[int]) -> dict:
    """
    Weighted average of multiple model state_dicts.

    state_dicts:   list of model.state_dict() from each Cluster Head
    sample_counts: list of how many training samples each CH used
                   (this weighting is what makes it FedAvg rather than
                   a plain unweighted average)

    Returns a new state_dict — load it into your global model with
    global_model.load_state_dict(result).
    """
    assert len(state_dicts) == len(sample_counts), "Mismatched lists"
    assert len(state_dicts) > 0, "Need at least one client"

    total_samples = sum(sample_counts)
    global_state = copy.deepcopy(state_dicts[0])

    # zero out before accumulating
    for key in global_state:
        global_state[key] = torch.zeros_like(global_state[key], dtype=torch.float32)

    for state_dict, n_samples in zip(state_dicts, sample_counts):
        weight = n_samples / total_samples
        for key in global_state:
            global_state[key] += state_dict[key].float() * weight

    return global_state


if __name__ == "__main__":
    from tiny_dqn import CandidateDQN

    # Simulate 3 Cluster Heads with slightly different trained weights
    ch1, ch2, ch3 = CandidateDQN(), CandidateDQN(), CandidateDQN()
    for p in ch2.parameters():
        p.data += 0.01
    for p in ch3.parameters():
        p.data -= 0.01

    merged_state = fedavg(
        state_dicts=[ch1.state_dict(), ch2.state_dict(), ch3.state_dict()],
        sample_counts=[120, 80, 200],  # e.g. R2's cluster, R3's cluster, R1's cluster
    )

    global_model = CandidateDQN()
    global_model.load_state_dict(merged_state)
    print("FedAvg merge complete. Global model parameter count:",
          global_model.count_parameters())

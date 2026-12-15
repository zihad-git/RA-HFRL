"""
RA-HFRL — export a Python simulation run into a NetAnim-viewable XML trace.

WHY THIS EXISTS
----------------
NetAnim was previously only used for the separate NS-3 C++ testbed
(ns3/phase1_topology.cc). This script lets you load the PYTHON
hierarchical training simulation's actual dynamics into the SAME
NetAnim tool: node positions, IP addresses, Cluster Head role changes
over time (color-coded, updating every episode as SDN re-elects), and
sampled routing decisions animated as packets (Member -> Cluster Head
-> Gateway, matching the real data path).

WHAT YOU'LL SEE IN NETANIM
----------------------------
- Node colors: yellow = Gateway, green = Cluster Head (changes over
  time as SDN adaptively re-elects), gray = Member Node
- Each node's IP address (10.1.1.<id+1>, View menu -> "Show Node IP")
- Animated packets flowing Member -> Cluster Head -> Gateway, sampled
  from the run's actual logged routing decisions (capped at
  --max_packets to keep the file a reasonable size / NetAnim responsive)

USAGE
    python3 scripts/export_netanim.py results/study_main/full_ra_hfrl/<run_id> \
        --out figures/netanim_trace.xml --max_packets 5000

Then in NetAnim: File -> Open -> figures/netanim_trace.xml -> press play.
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd


def regenerate_positions(n_nodes: int, seed: int, area_size: float = 400.0):
    """Must exactly match WMNRoutingEnv's own position generation
    (pytorch/sim_env.py) so positions here match what the live dashboard
    and cluster_map_final.png showed for this exact run."""
    pos_rng = random.Random(seed)
    return {i: (pos_rng.uniform(0, area_size), pos_rng.uniform(0, area_size))
            for i in range(n_nodes)}


def export_netanim(run_dir: Path, out_path: Path, max_packets: int = 5000,
                    episode_time_scale: float = 10.0):
    cfg = json.loads((run_dir / "config.json").read_text())
    n_nodes = cfg["n_nodes"]
    seed = cfg.get("seed", 0)
    positions = regenerate_positions(n_nodes, seed)

    events_path = run_dir / "routing_events.csv"
    energy_path = run_dir / "energy_timeline.csv"
    if not events_path.exists():
        raise SystemExit(f"No routing_events.csv found in {run_dir}")

    events = pd.read_csv(events_path)
    energy = pd.read_csv(energy_path) if energy_path.exists() else None

    # Figure out the Gateway id the same way everything else in this
    # project does (node 0, matching ns3/phase1_topology.cc's convention).
    gateway_id = 0

    lines = ['<anim ver="netanim-3.109" filetype="animation" >']

    # ---- static node declarations ----
    for i in range(n_nodes):
        x, y = positions[i]
        lines.append(f'<node id="{i}" sysId="0" locX="{x:.4f}" locY="{y:.4f}" />')

    # ---- IP addresses (matches ns3/phase1_topology.cc's 10.1.1.x scheme) ----
    for i in range(n_nodes):
        lines.append(f'<ip n="{i}" >')
        lines.append(f'<address >10.1.1.{i + 1}</address>')
        lines.append('</ip>')

    # ---- node color over time: yellow=Gateway, green=CH, gray=Member ----
    YELLOW = (255, 255, 0)
    GREEN = (0, 200, 0)
    GRAY = (150, 150, 150)
    if energy is not None and "is_cluster_head" in energy.columns:
        episodes = sorted(energy["episode"].unique())
        for ep in episodes:
            t = ep * episode_time_scale
            ep_rows = energy[energy["episode"] == ep].set_index("node_id")
            for i in range(n_nodes):
                if i == gateway_id:
                    r, g, b = YELLOW
                elif i in ep_rows.index and bool(ep_rows.loc[i, "is_cluster_head"]):
                    r, g, b = GREEN
                else:
                    r, g, b = GRAY
                lines.append(f'<nu p="c" t="{t:.2f}" id="{i}" r="{r}" g="{g}" b="{b}" />')
    else:
        # no SDN (flat network) - everyone the same color except Gateway
        for i in range(n_nodes):
            r, g, b = YELLOW if i == gateway_id else GRAY
            lines.append(f'<nu p="c" t="0" id="{i}" r="{r}" g="{g}" b="{b}" />')

    # ---- sampled packet animation: Member -> Cluster Head hops ----
    # Only animate events that actually survived Stage 1 (stage1_kept=True)
    # to keep the trace focused on the "real" traffic, matching the spirit
    # of the two-stage filtering the whole project is about.
    kept_events = events[events["stage1_kept"] == True].copy()
    if len(kept_events) > max_packets:
        kept_events = kept_events.sample(n=max_packets, random_state=0).sort_values("event_id")
        print(f"NOTE: {len(events[events['stage1_kept']==True])} kept events found, "
              f"sampled down to {max_packets} for the animation (use --max_packets to change).")

    uid = 0
    for _, row in kept_events.iterrows():
        src = int(row["node_id"])
        dst = int(row["cluster_head"]) if "cluster_head" in row and not pd.isna(row["cluster_head"]) else gateway_id
        if src == dst:
            continue
        ep = row["episode"]
        t_tx = ep * episode_time_scale + (uid % 1000) * (episode_time_scale / 1000.0)
        t_rx = t_tx + 0.05
        lines.append(f'<pr uId="{uid}" fId="{src}" fbTx="{t_tx:.6f}" />')
        lines.append(f'<wpr uId="{uid}" tId="{dst}" fbRx="{t_rx:.6f}" lbRx="0" />')
        uid += 1

    lines.append('</anim>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"Wrote {out_path}  ({n_nodes} nodes, {uid} animated packets)")
    print("Open in NetAnim: File -> Open -> select this file -> press play")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path,
                     help="a specific run folder, e.g. results/study_main/full_ra_hfrl/<run_id>")
    ap.add_argument("--out", type=Path, default=Path("figures/netanim_trace.xml"))
    ap.add_argument("--max_packets", type=int, default=5000,
                     help="cap on animated packets, to keep NetAnim responsive")
    ap.add_argument("--episode_time_scale", type=float, default=10.0,
                     help="simulated seconds per episode in the NetAnim timeline")
    args = ap.parse_args()
    export_netanim(args.run_dir, args.out, args.max_packets, args.episode_time_scale)

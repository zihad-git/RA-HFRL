"""
plot_live_dashboard_offline.py

Regenerate the exact 4 live-dashboard panels (reward curve, CMI retention
%, cluster map, decision latency) OFFLINE, from saved CSVs - no need to
have used --live or --record_video during the original run. Works because
hierarchical_train.py now logs pct_retained_running, decision_latency_ms_
rolling, node_positions, and cluster_snapshot every episode unconditionally
(see README.md changelog #29).

Usage:
    python3 scripts/plot_live_dashboard_offline.py <run_dir> [--episode N] [--out FILE.png]

    <run_dir>   a single run's folder, e.g.
                results/study_main/full_ra_hfrl/<run_id>
    --episode   which episode's cluster map to draw (default: last episode
                logged). The reward/retention/latency curves always show
                the FULL history up to that episode.
    --out       output PNG path (default: <run_dir>/dashboard_offline_ep<N>.png)

Example:
    python3 scripts/plot_live_dashboard_offline.py \\
        results/study_main/full_ra_hfrl/<run_id> \\
        --episode 20
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_episode_reward(run_dir: Path) -> pd.DataFrame:
    """episode_reward.csv has one row per (episode, metric) pair, written by
    RunLogger.log_scalar() as columns step/metric/value - pivot it into one
    row per episode, one column per metric name."""
    df = pd.read_csv(run_dir / "episode_reward.csv")
    pivoted = df.pivot_table(index="step", columns="metric", values="value").reset_index()
    pivoted = pivoted.rename(columns={"step": "episode"})
    return pivoted.sort_values("episode")


def draw_cluster_map_offline(ax, run_dir: Path, episode: int, gateway_id: int = 0):
    positions_df = pd.read_csv(run_dir / "node_positions.csv")
    positions = {int(row.node_id): (row.x, row.y) for row in positions_df.itertuples()}

    snap_df = pd.read_csv(run_dir / "cluster_snapshot.csv")
    if snap_df.empty:
        ax.set_title("No cluster_snapshot data (SDN was off this run)")
        return
    row = snap_df[snap_df["episode"] == episode]
    if row.empty:
        row = snap_df.iloc[[-1]]  # fall back to last available episode
        episode = int(row["episode"].iloc[0])
    row = row.iloc[0]

    cluster_heads = set()
    if isinstance(row["cluster_heads"], str) and row["cluster_heads"]:
        cluster_heads = set(int(x) for x in row["cluster_heads"].split(","))

    member_of = {}
    if isinstance(row["member_of"], str) and row["member_of"]:
        for pair in row["member_of"].split(","):
            nid, ch = pair.split(":")
            member_of[int(nid)] = int(ch)

    colors = plt.cm.tab20.colors
    ch_color = {ch: colors[i % len(colors)] for i, ch in enumerate(sorted(cluster_heads))}

    for nid, (x, y) in positions.items():
        if nid == gateway_id:
            continue
        if nid in cluster_heads:
            ax.scatter(x, y, marker="*", s=200, color=ch_color.get(nid, "gray"),
                       edgecolors="black", zorder=3)
        else:
            ch = member_of.get(nid)
            color = ch_color.get(ch, "lightgray")
            ax.scatter(x, y, marker="o", s=60, color=color, edgecolors="black", zorder=2)
            if ch is not None and ch in positions:
                cx, cy = positions[ch]
                ax.plot([x, cx], [y, cy], color=color, alpha=0.4, linewidth=0.8, zorder=1)

    gx, gy = positions.get(gateway_id, (0, 0))
    ax.scatter(gx, gy, marker="s", s=250, color="yellow", edgecolors="black", zorder=4)
    ax.annotate("Gateway", (gx, gy), textcoords="offset points", xytext=(5, 5), fontweight="bold")

    ax.set_title(f"Cluster map — episode {episode}, {len(cluster_heads)} Cluster Heads")
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--episode", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir
    if not run_dir.exists():
        print(f"ERROR: {run_dir} does not exist")
        sys.exit(1)

    ep_df = load_episode_reward(run_dir)
    if ep_df.empty:
        print(f"ERROR: no episode_reward.csv data found in {run_dir}")
        sys.exit(1)

    last_episode = int(ep_df["episode"].max())
    episode = args.episode if args.episode is not None else last_episode
    ep_df_upto = ep_df[ep_df["episode"] <= episode]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax_reward, ax_retention, ax_cluster, ax_latency = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    ax_reward.plot(ep_df_upto["episode"], ep_df_upto["mean_reward"], color="#4C72B0")
    ax_reward.set_title(f"Mean episode reward (ep {episode+1}/{last_episode+1})")
    ax_reward.set_xlabel("Episode (simulation time)")
    ax_reward.set_ylabel("Mean reward")

    if "pct_retained_running" in ep_df_upto.columns:
        ax_retention.plot(ep_df_upto["episode"], ep_df_upto["pct_retained_running"], color="#DD8452")
    ax_retention.set_title("CMI retention % (running)")
    ax_retention.set_xlabel("Episode (simulation time)")
    ax_retention.set_ylabel("% experiences retained (Stage 1)")
    ax_retention.set_ylim(0, 100)

    if (run_dir / "node_positions.csv").exists() and (run_dir / "cluster_snapshot.csv").exists():
        draw_cluster_map_offline(ax_cluster, run_dir, episode)
    else:
        ax_cluster.set_title("No cluster map data in this run (older run, before fix #29)")

    if "decision_latency_ms_rolling" in ep_df_upto.columns:
        ax_latency.plot(ep_df_upto["episode"], ep_df_upto["decision_latency_ms_rolling"], color="#C44E52")
    ax_latency.set_title("Decision latency, rolling avg")
    ax_latency.set_xlabel("Episode (simulation time)")
    ax_latency.set_ylabel("Latency (ms)")

    fig.suptitle(f"RA-HFRL — offline-reconstructed dashboard\n{run_dir.name}")
    fig.tight_layout()

    out_path = args.out or (run_dir / f"dashboard_offline_ep{episode}.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

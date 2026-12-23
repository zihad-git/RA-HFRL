"""
RA-HFRL — render the WMN topology + actual observed wireless connectivity
straight from a NetAnim trace XML, without needing the NetAnim GUI at all.

WHY THIS EXISTS
---------------
NetAnim's animation canvas can fail to render under some WSLg/Qt5 GPU
setups even though the underlying trace data is completely fine (see the
guideline's troubleshooting notes) — the packet events (<pr>, <wpr> tags)
are still faithfully written by ns-3's AnimationInterface regardless of
whether NetAnim can play them back. This script reads those events
directly and draws a static topology figure that is arguably MORE useful
for a paper than a NetAnim screenshot: instead of an assumed radio range,
it draws the edges your simulation actually observed (which node
successfully received a transmission from which), with edge thickness
proportional to how often that link carried traffic.

USAGE
    python3 scripts/plot_topology_from_netanim.py <path/to/phase1_topology.xml> \
        [--gateway-id 0] [--source-id N] [--out figures/topology.png]

If --source-id is omitted, it's inferred as the node with the most
transmissions logged in <pr> events (a reasonable proxy for "the busy
source node" in the Phase 1 script's single-flow setup).
"""

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def parse_netanim_xml(path: Path):
    text = path.read_text(errors="ignore")

    nodes = {}
    for m in re.finditer(
        r'<node id="(\d+)"[^>]*locX="([-\d.]+)"[^>]*locY="([-\d.]+)"', text
    ):
        nid, x, y = int(m.group(1)), float(m.group(2)), float(m.group(3))
        nodes[nid] = (x, y)

    # <pr uId="…" fId="…" fbTx="…" />  -> transmitter of packet uId
    tx_of = {}
    tx_count = Counter()
    for m in re.finditer(r'<pr uId="(\d+)" fId="(\d+)"', text):
        uid, fid = int(m.group(1)), int(m.group(2))
        tx_of[uid] = fid
        tx_count[fid] += 1

    # <wpr uId="…" tId="…" .../>  -> receiver of packet uId
    edge_weight = defaultdict(int)
    for m in re.finditer(r'<wpr uId="(\d+)" tId="(\d+)"', text):
        uid, tid = int(m.group(1)), int(m.group(2))
        fid = tx_of.get(uid)
        if fid is not None and fid != tid:
            key = tuple(sorted((fid, tid)))
            edge_weight[key] += 1

    return nodes, tx_count, edge_weight


def plot_topology(nodes, tx_count, edge_weight, gateway_id, source_id, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 8))

    max_w = max(edge_weight.values()) if edge_weight else 1
    for (a, b), w in edge_weight.items():
        if a not in nodes or b not in nodes:
            continue
        xa, ya = nodes[a]
        xb, yb = nodes[b]
        ax.plot([xa, xb], [ya, yb], color="#4C72B0",
                alpha=min(1.0, 0.15 + 0.85 * w / max_w),
                linewidth=0.5 + 2.5 * w / max_w, zorder=1)

    xs = [p[0] for p in nodes.values()]
    ys = [p[1] for p in nodes.values()]
    sizes = [60 + 400 * (tx_count.get(nid, 0) / max(1, max(tx_count.values() or [1])))
             for nid in nodes]
    colors = []
    for nid in nodes:
        if nid == gateway_id:
            colors.append("#2ca02c")
        elif nid == source_id:
            colors.append("#d62728")
        else:
            colors.append("#888888")

    ax.scatter(xs, ys, s=sizes, c=colors, edgecolors="black", linewidths=0.6, zorder=2)
    for nid, (x, y) in nodes.items():
        ax.annotate(str(nid), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)

    legend_elems = [
        Line2D([0], [0], marker='o', color='w', label='Gateway',
               markerfacecolor='#2ca02c', markersize=10, markeredgecolor="black"),
        Line2D([0], [0], marker='o', color='w', label='Source node',
               markerfacecolor='#d62728', markersize=10, markeredgecolor="black"),
        Line2D([0], [0], marker='o', color='w', label='Other nodes',
               markerfacecolor='#888888', markersize=8, markeredgecolor="black"),
        Line2D([0], [0], color='#4C72B0', lw=2, label='Observed wireless link\n(thicker = more traffic)'),
    ]
    ax.legend(handles=legend_elems, loc="upper right", fontsize=8, framealpha=0.9)

    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"wrote {out_path}  ({len(nodes)} nodes, {len(edge_weight)} observed links)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xml_path", type=Path)
    ap.add_argument("--gateway-id", type=int, default=0)
    ap.add_argument("--source-id", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--title", default="RA-HFRL WMN testbed — observed topology & wireless connectivity")
    args = ap.parse_args()

    nodes, tx_count, edge_weight = parse_netanim_xml(args.xml_path)
    if not nodes:
        print("No <node> entries found — is this a valid NetAnim trace file?", file=sys.stderr)
        sys.exit(1)

    source_id = args.source_id
    if source_id is None and tx_count:
        source_id = tx_count.most_common(1)[0][0]

    out_path = args.out or (Path(__file__).resolve().parents[1] / "figures" / "topology_observed.png")
    out_path.parent.mkdir(exist_ok=True)
    plot_topology(nodes, tx_count, edge_weight, args.gateway_id, source_id, out_path, args.title)

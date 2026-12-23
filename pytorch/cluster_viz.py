"""
RA-HFRL — shared network/cluster map drawing function.

Used by BOTH live_dashboard.py (live view) and run_studies.py
(saved final figure) so the two never drift out of sync.

Two rendering modes, chosen automatically:

WITH SDN (sdn is not None) - shows, all visually distinct:
  - Gateway (yellow square) - the WMN's single sink node, fixed at node
    id `gateway_id` (default 0, matching ns3/phase1_topology.cc's own
    convention of node 0 = Gateway)
  - SDN Controller (black diamond, drawn above the network area since
    it's a logical control-plane entity, not a physical node with a
    real position) - dashed grey lines show which Cluster Heads it is
    currently controlling
  - Cluster Heads (colored stars, one color per cluster)
  - Member Nodes (colored dots, same color as their Cluster Head)
  - CH -> Gateway links (solid black, the data-plane path traffic
    actually takes toward the sink)
  - Member -> CH links (solid colored, one color per cluster)

WITHOUT SDN (sdn is None, e.g. the "without_sdn" ablation condition) -
this used to just blank the panel with a text label, which looked like
the whole network had disappeared. It hasn't - there's simply no
clustering to show for this condition. Now draws the actual flat
network instead: every node's real position (from `positions`, which
WMNRoutingEnv always generates regardless of whether SDN is used),
Gateway highlighted, and a direct link from every node to the Gateway
(since without SDN tiering, routing is flat/unclustered).
"""
from matplotlib.lines import Line2D


def draw_cluster_map(ax, sdn, gateway_id: int = 0, cmap_name: str = "tab20",
                      plt=None, positions: dict = None, n_nodes: int = None,
                      legend_inside: bool = False):
    """
    sdn:        an SDNController instance, or None if SDN is disabled for
                this condition.
    positions:  required when sdn is None - pass env.positions (dict of
                node_id -> (x, y)) so the flat network can still be drawn.
    n_nodes:    required when sdn is None, for the title.
    """
    if plt is None:
        import matplotlib.pyplot as plt
    ax.cla()

    if sdn is None:
        _draw_flat_network(ax, positions, gateway_id, n_nodes, legend_inside=legend_inside)
        return ax

    chs = sorted(sdn.cluster_heads)
    cmap = plt.get_cmap(cmap_name)
    clusters = sdn.clusters_dict()

    xs_all = [p[0] for p in sdn.positions.values()]
    ys_all = [p[1] for p in sdn.positions.values()]
    y_range = max(ys_all) - min(ys_all) if ys_all else 1
    sdn_ctrl_x = (min(xs_all) + max(xs_all)) / 2 if xs_all else 0
    sdn_ctrl_y = max(ys_all) + 0.15 * y_range + 1 if ys_all else 1

    # SDN control-plane links (dashed, faint) - drawn first, underneath everything
    for ch in chs:
        chx, chy = sdn.positions[ch]
        ax.plot([sdn_ctrl_x, chx], [sdn_ctrl_y, chy], color="gray", linestyle="--",
                 alpha=0.25, linewidth=0.8, zorder=0)

    # per-cluster: CH->Gateway link, Member->CH links, member dots, CH star
    gw_x, gw_y = sdn.positions.get(gateway_id, (sdn_ctrl_x, min(ys_all) if ys_all else 0))
    for i, ch in enumerate(chs):
        color = cmap(i % 20)
        chx, chy = sdn.positions[ch]
        if ch != gateway_id:
            ax.plot([chx, gw_x], [chy, gw_y], color="black", alpha=0.35, linewidth=1.3, zorder=1)
        members = [m for m in clusters.get(ch, [ch]) if m != ch]
        for m in members:
            mx, my = sdn.positions[m]
            ax.plot([chx, mx], [chy, my], color=color, alpha=0.6, linewidth=1, zorder=1)
        if members:
            ax.scatter([sdn.positions[m][0] for m in members],
                       [sdn.positions[m][1] for m in members],
                       color=color, s=40, edgecolors="black", linewidths=0.3, zorder=2)
        ax.scatter([chx], [chy], color=color, s=150, marker="*",
                    edgecolors="black", linewidths=0.7, zorder=3)

    # SDN Controller marker (logical, not physical - drawn above the network)
    ax.scatter([sdn_ctrl_x], [sdn_ctrl_y], marker="D", s=140, color="black", zorder=5)
    ax.annotate("SDN Controller", (sdn_ctrl_x, sdn_ctrl_y), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=8, fontweight="bold")

    # Gateway marker (physical node, always visually on top)
    ax.scatter([gw_x], [gw_y], color="yellow", edgecolors="black", linewidths=1.5,
                s=220, marker="s", zorder=6)
    ax.annotate(f"Gateway (node {gateway_id})", (gw_x, gw_y), textcoords="offset points",
                xytext=(8, 8), fontsize=8, fontweight="bold")

    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    ax.set_title(f"Cluster map — {len(chs)} Cluster Heads, Gateway = node {gateway_id}")

    legend_elems = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='yellow',
               markeredgecolor='black', markersize=10, label='Gateway'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor='black', markersize=8,
               label='SDN Controller'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gray',
               markeredgecolor='black', markersize=12, label='Cluster Head'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markeredgecolor='black', markersize=8, label='Member Node'),
        Line2D([0], [0], color='black', alpha=0.4, lw=1.3, label='CH -> Gateway (data)'),
        Line2D([0], [0], color='gray', linestyle='--', alpha=0.4, lw=1, label='SDN control link'),
    ]
    # Legend placed OUTSIDE the axes (to the right), not overlapping the
    # network drawing - bbox_to_anchor=(1.02, 1) anchors it just past the
    # right edge. Callers saving this as a standalone figure should use
    # fig.savefig(..., bbox_inches="tight") or the legend will be clipped.
    ax.legend(handles=legend_elems, **(
        dict(loc='lower left', fontsize=5, framealpha=0.85) if legend_inside else
        dict(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=7, framealpha=0.9, borderaxespad=0.0)))
    return ax


def _draw_flat_network(ax, positions, gateway_id, n_nodes, legend_inside: bool = False):
    if not positions:
        ax.set_title("Network view unavailable (no node positions)")
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        return

    gw_x, gw_y = positions.get(gateway_id, (0, 0))
    for nid, (x, y) in positions.items():
        if nid == gateway_id:
            continue
        ax.plot([gw_x, x], [gw_y, y], color="#4C72B0", alpha=0.25, linewidth=0.8, zorder=1)
    other_xs = [p[0] for nid, p in positions.items() if nid != gateway_id]
    other_ys = [p[1] for nid, p in positions.items() if nid != gateway_id]
    ax.scatter(other_xs, other_ys, color="#4C72B0", s=35, edgecolors="black",
               linewidths=0.3, zorder=2)
    ax.scatter([gw_x], [gw_y], color="yellow", edgecolors="black", linewidths=1.5,
               s=220, marker="s", zorder=6)
    ax.annotate(f"Gateway (node {gateway_id})", (gw_x, gw_y), textcoords="offset points",
                xytext=(8, 8), fontsize=8, fontweight="bold")

    n = n_nodes if n_nodes is not None else len(positions)
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    ax.set_title(f"Network — SDN disabled ({n} nodes, flat routing, no clustering)")

    legend_elems = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='yellow',
               markeredgecolor='black', markersize=10, label='Gateway'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#4C72B0',
               markeredgecolor='black', markersize=8, label='Node (no tiering)'),
        Line2D([0], [0], color='#4C72B0', alpha=0.4, lw=1, label='Node -> Gateway (flat)'),
    ]
    ax.legend(handles=legend_elems, **(
        dict(loc='lower left', fontsize=5, framealpha=0.85) if legend_inside else
        dict(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=7, framealpha=0.9, borderaxespad=0.0)))

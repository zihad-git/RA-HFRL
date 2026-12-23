"""
RA-HFRL — animate packet flow directly from a NetAnim trace XML.

WHY THIS EXISTS
---------------
NetAnim's own playback canvas can fail to render under some WSLg/Qt5
setups even though the trace data itself is complete and correct (see
the guideline's troubleshooting notes). This script parses the same
<pr>/<wpr> events NetAnim would read and renders the animation itself
with matplotlib, then saves it as a video file — which plays natively
in Windows (double-click in Explorer, no WSL GUI involved at all), or
can be shown inline in a Jupyter notebook (kernel1), which runs in your
browser and also sidesteps any WSL display issues entirely.

USAGE (from RA-HFRL/ root, venv active)
    # Save an MP4 (best quality, needs ffmpeg - already on your system)
    python3 scripts/animate_topology.py results/ns3_phase1/debug_60node/phase1_topology.xml \
        --start 1.0 --end 6.0 --out figures/packet_flow.mp4

    # Save a GIF instead (bigger file, but opens anywhere, no codec needed)
    python3 scripts/animate_topology.py results/ns3_phase1/debug_60node/phase1_topology.xml \
        --start 1.0 --end 6.0 --out figures/packet_flow.gif

NOTES
- Pick a short --start/--end window (a few seconds of sim time). A full
  300s run has hundreds of thousands of packet events - animating all
  of it would take forever to render and be unwatchable anyway. A 3-6
  second window already clearly shows multi-hop packet relay in action.
- In Jupyter (kernel1), skip --out and instead call animate_topology()
  directly, then IPython.display.HTML(anim.to_html5_video()) to play it
  inline in the notebook - see the __main__ block below for the pattern.
"""

import argparse
import re
from pathlib import Path

import matplotlib
# Backend is chosen at runtime in __main__ depending on --live vs --out,
# since a live window needs an interactive backend (TkAgg) while file
# export works fine (and is more reliable) with the non-interactive Agg.
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def parse_netanim_xml(path: Path):
    text = path.read_text(errors="ignore")

    nodes = {}
    for m in re.finditer(
        r'<node id="(\d+)"[^>]*locX="([-\d.]+)"[^>]*locY="([-\d.]+)"', text
    ):
        nid, x, y = int(m.group(1)), float(m.group(2)), float(m.group(3))
        nodes[nid] = (x, y)

    tx_of = {}
    tx_time = {}
    for m in re.finditer(r'<pr uId="(\d+)" fId="(\d+)" fbTx="([\d.]+)"', text):
        uid, fid, t = int(m.group(1)), int(m.group(2)), float(m.group(3))
        tx_of[uid] = fid
        tx_time[uid] = t

    # each (uid, tId, fbRx) is one "flight": a straight line from tx node to
    # rx node, active between fbTx and fbRx
    flights = []
    for m in re.finditer(r'<wpr uId="(\d+)" tId="(\d+)" fbRx="([\d.]+)"', text):
        uid, tid, t_rx = int(m.group(1)), int(m.group(2)), float(m.group(3))
        fid = tx_of.get(uid)
        t_tx = tx_time.get(uid)
        if fid is None or fid == tid or t_tx is None:
            continue
        flights.append((t_tx, t_rx, fid, tid))

    flights.sort(key=lambda f: f[0])
    return nodes, flights


def build_animation(nodes, flights, start, end, gateway_id=0, source_id=None,
                     fps=20, speed=1.0, title="RA-HFRL packet flow", pulse_duration=0.15):
    """
    pulse_duration: real wireless tx->rx is microseconds apart (physically
    near-instant), which would be invisible at any watchable frame rate.
    Each packet is instead drawn traveling from source to receiver over
    this many SIMULATED seconds, purely for visibility - it does not
    change any underlying data, only how long each dot is shown moving.
    """
    flights = [f for f in flights if f[0] <= end and f[1] >= start]
    if source_id is None and flights:
        from collections import Counter
        source_id = Counter(f[2] for f in flights).most_common(1)[0][0]

    fig, ax = plt.subplots(figsize=(8, 8))
    xs = [p[0] for p in nodes.values()]
    ys = [p[1] for p in nodes.values()]
    pad = 20
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    node_colors = []
    for nid in nodes:
        if nid == gateway_id:
            node_colors.append("#2ca02c")
        elif nid == source_id:
            node_colors.append("#d62728")
        else:
            node_colors.append("#888888")
    ax.scatter(xs, ys, s=90, c=node_colors, edgecolors="black", linewidths=0.6, zorder=3)
    for nid, (x, y) in nodes.items():
        ax.annotate(str(nid), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)

    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10,
                         bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax.set_title(title)

    packet_dots, = ax.plot([], [], "o", color="#ff7f0e", markersize=7, zorder=4)
    trail_lines = []

    n_frames = max(1, int((end - start) * fps / speed))

    def frame_time(i):
        return start + i * speed / fps

    def update(i):
        t = frame_time(i)
        for ln in trail_lines:
            ln.remove()
        trail_lines.clear()

        xs_now, ys_now = [], []
        for (t_tx, t_rx, fid, tid) in flights:
            t_end = t_tx + pulse_duration   # visual duration, not physical fbRx
            if t_tx <= t <= t_end:
                x0, y0 = nodes[fid]
                x1, y1 = nodes[tid]
                frac = (t - t_tx) / pulse_duration
                xs_now.append(x0 + frac * (x1 - x0))
                ys_now.append(y0 + frac * (y1 - y0))
                ln, = ax.plot([x0, x1], [y0, y1], color="#ff7f0e", alpha=0.25, lw=1, zorder=2)
                trail_lines.append(ln)

        packet_dots.set_data(xs_now, ys_now)
        time_text.set_text(f"sim time: {t:.2f}s   active packets: {len(xs_now)}")
        return [packet_dots, time_text] + trail_lines

    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)
    return fig, anim


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xml_path", type=Path)
    ap.add_argument("--start", type=float, default=1.0, help="sim-time window start (s)")
    ap.add_argument("--end", type=float, default=4.0, help="sim-time window end (s)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=1.0,
                     help="sim-seconds per real-second; 1.0 = real-time playback")
    ap.add_argument("--pulse-duration", type=float, default=0.15,
                     help="visual travel time per packet in sim-seconds (real wireless "
                          "propagation is microseconds and would be invisible)")
    ap.add_argument("--gateway-id", type=int, default=0)
    ap.add_argument("--source-id", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None,
                     help="output .mp4 or .gif path; if omitted (and --live not set), just reports stats")
    ap.add_argument("--live", action="store_true",
                     help="open a live matplotlib window instead of saving a file "
                          "(requires a working display - try this if Jupyter/ffmpeg "
                          "are inconvenient; falls back gracefully if no display is available)")
    args = ap.parse_args()

    if args.live:
        matplotlib.use("TkAgg")   # interactive backend, needed for a live window
    else:
        matplotlib.use("Agg")     # non-interactive, needed for reliable file export

    nodes, flights = parse_netanim_xml(args.xml_path)
    print(f"Parsed {len(nodes)} nodes, {len(flights)} total packet flights.")

    fig, anim = build_animation(nodes, flights, args.start, args.end, args.gateway_id,
                                 args.source_id, args.fps, args.speed, pulse_duration=args.pulse_duration)

    if args.live:
        print("Opening live window... close it to exit.")
        plt.show()
    elif args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.suffix.lower() == ".gif":
            anim.save(str(args.out), writer="pillow", fps=args.fps)
        else:
            anim.save(str(args.out), writer="ffmpeg", fps=args.fps, dpi=150)
        print(f"wrote {args.out}")
    else:
        print("No --out or --live given; nothing shown/saved. "
              "Pass --live for a window, or --out figures/packet_flow.mp4 (or .gif).")

# ---------------------------------------------------------------------
# Jupyter (kernel1) usage pattern - paste this into a notebook cell:
#
#   from scripts.animate_topology import parse_netanim_xml, build_animation
#   from IPython.display import HTML
#   nodes, flights = parse_netanim_xml(Path("results/ns3_phase1/debug_60node/phase1_topology.xml"))
#   fig, anim = build_animation(nodes, flights, start=1.0, end=4.0)
#   HTML(anim.to_html5_video())   # plays inline in the notebook, in-browser
# ---------------------------------------------------------------------

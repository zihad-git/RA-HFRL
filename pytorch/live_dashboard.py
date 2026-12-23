"""
RA-HFRL — live training dashboard.

12 panels (3 x 4), updated every episode during a live run:
  row 1: mean reward | PDR | end-to-end delay | CMI retention % (running)
  row 2: cluster map | latency (inference / full event / time-to-forward)
         | cumulative communication bytes | CH training workload (this episode)
  row 3: energy (mean/min residual) | CMI score distribution + threshold
         | CH replay-buffer occupancy | CMI retention % per node
Every panel is drawn from the same numbers that are saved to
results/<phase>/<run>/episode_metrics.csv, ch_workload.csv, per_node_stats.csv
and routing_events.csv, so any panel can be re-plotted later.

Used by run_studies.py's --live and/or --record_video flags.
--live opens a real interactive TkAgg window (confirmed working under
WSLg in earlier testing - if it doesn't render on your system, drop
--live, the video (if requested) is captured independently of whether
the window actually displays anything).

RECORDING DESIGN (important - read if you're debugging a short/missing
video): earlier versions kept a single ffmpeg subprocess pipe open via
matplotlib's FFMpegWriter for the ENTIRE run (~35 minutes across 25+
individual training runs). That's fragile over that long a span - a
transient pipe hiccup silently kills the ffmpeg process partway through,
and every frame after that point is lost with no error raised, which is
exactly what caused videos to only contain the first condition's first
run. This version instead saves each frame as its own PNG file (using
the same retry-safe file writing as everything else in this project),
then stitches every PNG into one MP4 with a SINGLE ffmpeg call at the
very end. If the script gets interrupted before that final stitch, the
raw PNG frames are still on disk and can be stitched manually - see
scripts/stitch_video.py.
"""
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cluster_viz import draw_cluster_map


class LiveDashboard:
    @staticmethod
    def _try_enable_live_backend():
        """
        Try to switch to TkAgg and actually create a throwaway test window,
        falling back to Agg (and returning False) if EITHER step fails.

        BUGFIX: this used to crash the ENTIRE simulation run with a raw
        traceback the instant --live was passed on a system without a
        working live-window setup - meaning --live failing for ANY reason
        took --record_video and the whole simulation down with it too,
        since the crash happened before any conditions had even started
        running. There are actually TWO distinct ways this can fail, and
        both need to be caught:
          1. matplotlib.use("TkAgg") itself raising ImportError - most
             commonly tkinter simply isn't installed
             (`ModuleNotFoundError: No module named 'tkinter'`).
          2. The backend switch SUCCEEDING but actually creating a window
             later failing anyway, because there's no real display
             available (e.g. WSLg/X server not running even though
             tkinter itself is installed) - this raises a DIFFERENT
             ImportError at figure-creation time, not at matplotlib.use()
             time, so catching only the first case is not enough.
        Both are now caught here (by actually attempting to build and
        immediately close a test figure, not just switching the backend
        name), a clear actionable message is printed, and the run
        continues WITHOUT a live window instead of taking everything else
        down with it.
        """
        try:
            matplotlib.use("TkAgg")
            import matplotlib.pyplot as plt
            test_fig = plt.figure()
            plt.close(test_fig)
            return True
        except Exception as e:
            print(f"WARNING: could not open a live window ({e}).")
            print("  If tkinter isn't installed: sudo apt install -y python3-tk")
            print("  If tkinter IS installed but this still fails, there's likely "
                  "no display available (e.g. WSLg/X server not running).")
            print("  Continuing WITHOUT the live window - the rest of the run "
                  "(including --record_video, if requested) will proceed normally.")
            matplotlib.use("Agg")
            return False

    def __init__(self, n_nodes, gateway_id=0, title="RA-HFRL — live training",
                 live=True, record_path=None, record_fps=2, record_dpi=80, data_dir=None):
        """
        live:         open a real interactive window (needs a working
                       display/TkAgg; drop this if you only want the video)
        record_path:  if given, save every frame as a PNG into a sibling
                       "<record_path stem>_frames/" folder during the run,
                       then stitch them all into an MP4 at this path when
                       close() is called (needs ffmpeg on PATH: sudo apt
                       install -y ffmpeg). Works independently of `live` -
                       you can record without a visible window, or watch
                       live without recording, or both at once.
        """
        if live:
            live = self._try_enable_live_backend()
        else:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.plt = plt
        self.live = live
        self.gateway_id = gateway_id
        if live:
            plt.ion()
        self.fig, self.axes = plt.subplots(3, 4, figsize=(22, 13))
        self.title_base = title
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self._last_rows = None
        self._last_label = ""
        self.context_label = ""
        self.fig.suptitle(title)
        self.n_nodes = n_nodes
        self.ax_cluster = self.axes[1, 0]
        self.fig.subplots_adjust(left=0.04, right=0.99, bottom=0.05, top=0.92,
                                 wspace=0.28, hspace=0.42)

        self.record_path = None
        self.frames_dir = None
        self.record_fps = record_fps
        self.record_dpi = record_dpi
        self._frame_count = 0
        if record_path is not None:
            self.record_path = Path(record_path)
            self.frames_dir = self.record_path.with_name(self.record_path.stem + "_frames")
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            self._save_frame()  # frame 0: initial empty axes

        if live:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

    def _save_frame(self):
        """Write the current figure state as the next numbered PNG. Retries
        on transient PermissionError, same reasoning as ra_hfrl_logger.py's
        _open_with_retry - Windows-mounted drives occasionally hold a brief
        lock on a just-created file. Any OTHER exception (disk full, bad
        path, etc.) is also caught here rather than left to propagate -
        this runs inside update(), which is called from deep inside the
        actual training loop (live_callback), so an uncaught exception
        here wouldn't just lose the video, it would crash the ENTIRE
        simulation run and lose all your training results over a
        video-recording glitch. A missing/corrupt video frame is a much
        smaller problem than losing hours of training - so recording
        failures are logged as warnings and the run continues either way."""
        path = self.frames_dir / f"frame_{self._frame_count:06d}.png"
        last_err = None
        for attempt in range(5):
            try:
                self.fig.savefig(path, dpi=self.record_dpi)
                self._frame_count += 1
                return
            except PermissionError as e:
                last_err = e
                time.sleep(0.05 * (2 ** attempt))
            except Exception as e:
                print(f"WARNING: failed to save frame {self._frame_count} "
                      f"(non-retryable: {e}). Continuing the simulation "
                      f"without this frame.")
                return
        print(f"WARNING: failed to save frame {self._frame_count} after retries: {last_err}")

    def set_context(self, label: str):
        """Call before each run to show which condition/seed is executing.
        (Per-run history now comes from the run's own ep_rows list, so there
        is nothing to reset here.)"""
        self._flush_data()
        self.context_label = label
        self.fig.suptitle(f"{self.title_base}\n{label}")

    def refresh(self):
        """Redraw the window so a title change (e.g. 'running headless') is visible."""
        if self.live:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            self.plt.pause(0.001)

    def _flush_data(self):
        """Write the per-episode numbers behind the panels of the run that just
        finished to <data_dir>/<label>.csv so the live view can be re-plotted."""
        if self.data_dir is None or not self._last_rows:
            return
        import csv, re
        self.data_dir.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", self._last_label).strip("_") or "run"
        rows = self._last_rows
        with open(self.data_dir / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        self._last_rows = None

    def update(self, stats: dict):
        import numpy as np
        rows = stats.get("ep_rows") or []
        self._last_rows = [dict(r) for r in rows]
        self._last_label = self.context_label
        ep = [r["episode"] for r in rows]
        col = lambda k: [r.get(k, 0) for r in rows]
        A = self.axes

        def line(ax, ys, title, ylabel, color="#4C72B0", ylim=None, labels=None):
            ax.cla()
            if labels is None:
                ax.plot(ep, ys, color=color, marker="o", markersize=2)
            else:
                for y, lab, c in zip(ys, labels, ["#4C72B0", "#DD8452", "#C44E52", "#55A868"]):
                    ax.plot(ep, y, label=lab, color=c, marker="o", markersize=2)
                ax.legend(fontsize=7)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Episode", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            if ylim:
                ax.set_ylim(*ylim)
            ax.tick_params(labelsize=7)

        line(A[0, 0], col("mean_reward"),
             f"Mean reward (ep {stats['episode']+1}/{stats['episodes']})", "reward")
        line(A[0, 1], col("pdr"), "Packet delivery ratio (PDR)", "PDR", "#55A868", (0, 1))
        line(A[0, 2], col("e2e_delay_ms"), "End-to-end delay (delivered, modelled)", "ms", "#C44E52")
        line(A[0, 3], col("retention_pct_running"),
             f"CMI retention % (running) - FedAvg rounds: {stats['fedavg_rounds']}",
             "% records retained", "#DD8452", (0, 105))

        sdn = stats.get("sdn")
        draw_cluster_map(self.ax_cluster, sdn, gateway_id=self.gateway_id, plt=self.plt,
                          positions=stats.get("positions"), n_nodes=stats.get("n_nodes"),
                          legend_inside=True)

        line(A[1, 1], [col("infer_latency_ms"), col("event_latency_ms"), col("forward_latency_ms")],
             "Latency: inference vs full event vs time-to-forward", "ms",
             labels=["inference only", "full event processing", "time-to-forward"])

        A[1, 2].cla()
        cum_exp = np.cumsum(col("exp_tx_bytes"))
        cum_tot = np.cumsum(col("total_comm_bytes"))
        cum_unf = np.cumsum(col("bytes_if_unfiltered"))
        A[1, 2].plot(ep, cum_unf, "k--", label="records if unfiltered")
        A[1, 2].plot(ep, cum_exp, color="#4C72B0", label="records sent (MN->CH)")
        A[1, 2].plot(ep, cum_tot, color="#DD8452", label="total incl. model updates")
        A[1, 2].set_title("Cumulative communication overhead", fontsize=9)
        A[1, 2].set_xlabel("Episode", fontsize=8); A[1, 2].set_ylabel("bytes", fontsize=8)
        A[1, 2].legend(fontsize=7); A[1, 2].tick_params(labelsize=7)

        A[1, 3].cla()
        chr_ = [r for r in (stats.get("ch_rows") or []) if r["train_steps"] > 0 or r["records_received"] > 0]
        if chr_:
            ids = [str(r["cluster_head"]) for r in chr_]
            xs = np.arange(len(ids))
            A[1, 3].bar(xs - .2, [r["records_received"] for r in chr_], .4, label="records received", color="#4C72B0")
            A[1, 3].bar(xs + .2, [r["train_steps"] for r in chr_], .4, label="training steps", color="#C44E52")
            A[1, 3].set_xticks(xs); A[1, 3].set_xticklabels(ids, rotation=90, fontsize=5)
            A[1, 3].legend(fontsize=7)
        A[1, 3].set_title("CH training workload (this episode)", fontsize=9)
        A[1, 3].set_xlabel("Cluster Head id", fontsize=8); A[1, 3].set_ylabel("count", fontsize=8)
        A[1, 3].tick_params(labelsize=7)

        line(A[2, 0], [col("mean_energy_frac"), col("min_energy_frac")],
             "Residual energy (fraction)", "fraction", ylim=(0, 1.02),
             labels=["mean over nodes", "weakest node"])

        A[2, 1].cla()
        sc = np.asarray(stats.get("cmi_scores") or [], dtype=float)
        if len(sc):
            thr = stats.get("cmi_threshold", 0.15)
            bins = np.linspace(0, max(0.5, float(sc.max())), 40)
            A[2, 1].hist(sc[sc < thr], bins=bins, color="#C44E52", alpha=.8, label="discarded")
            A[2, 1].hist(sc[sc >= thr], bins=bins, color="#4C72B0", alpha=.8, label="retained")
            A[2, 1].axvline(thr, color="k", ls="--"); A[2, 1].legend(fontsize=7)
        else:
            A[2, 1].text(0.5, 0.5, "CMI disabled in this condition", ha="center", transform=A[2, 1].transAxes)
        A[2, 1].set_title("CMI score distribution (threshold dashed)", fontsize=9)
        A[2, 1].set_xlabel("CMI score", fontsize=8); A[2, 1].set_ylabel("events", fontsize=8)
        A[2, 1].tick_params(labelsize=7)

        line(A[2, 2], [col("ch_buffer_occ_mean"), col("ch_buffer_occ_max")],
             "CH replay-buffer occupancy", "records", labels=["mean (active CHs)", "max"])

        A[2, 3].cla()
        ns = stats.get("node_stats") or {}
        if ns:
            ids = sorted(ns)
            ret = [100.0 * ns[i]["n_cmi_kept"] / max(1, ns[i]["n_events"]) for i in ids]
            A[2, 3].bar(ids, ret, color="#4C72B0")
            A[2, 3].set_ylim(0, 100)
        A[2, 3].set_title("CMI retention % per node (cumulative)", fontsize=9)
        A[2, 3].set_xlabel("Node id", fontsize=8); A[2, 3].set_ylabel("%", fontsize=8)
        A[2, 3].tick_params(labelsize=7)

        # (no tight_layout here: it costs ~1 s per frame with 12 panels; fixed
        #  margins are set once in __init__ instead)

        if self.live:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            self.plt.pause(0.001)
        else:
            self.fig.canvas.draw()

        if self.frames_dir is not None:
            self._save_frame()

    def _stitch_video(self):
        """Combine every saved PNG frame into one MP4 with a single ffmpeg
        call. Frames stay on disk afterward (small, useful for debugging /
        re-stitching at a different fps) unless you delete them yourself."""
        if self._frame_count == 0:
            print("No frames were captured, skipping video stitch.")
            return
        pattern = str(self.frames_dir / "frame_%06d.png")
        cmd = [
            "ffmpeg", "-y", "-framerate", str(self.record_fps),
            "-i", pattern, "-pix_fmt", "yuv420p",
            str(self.record_path),
        ]
        print(f"Stitching {self._frame_count} frames into {self.record_path} ...")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            print("WARNING: ffmpeg is not installed, so no video was made. Frames are safe at: "
                  f"{self.frames_dir}\n  Install it with: sudo apt install -y ffmpeg  "
                  "and re-stitch with scripts/stitch_video.py")
            return
        if result.returncode != 0:
            print(f"WARNING: ffmpeg stitch failed (return code {result.returncode}).")
            print(f"  Frames are safe at: {self.frames_dir}")
            print(f"  You can stitch them manually - see scripts/stitch_video.py, or run:")
            print(f"  ffmpeg -framerate {self.record_fps} -i \"{pattern}\" "
                  f"-pix_fmt yuv420p \"{self.record_path}\"")
            print(f"  ffmpeg stderr (last 500 chars): {result.stderr[-500:]}")
        else:
            print(f"Video saved: {self.record_path}  ({self._frame_count} frames, "
                  f"{self._frame_count / self.record_fps:.1f}s at {self.record_fps} fps)")

    def close(self):
        self._flush_data()
        if self.frames_dir is not None:
            self._stitch_video()
        if self.live:
            self.plt.ioff()
        self.plt.close(self.fig)

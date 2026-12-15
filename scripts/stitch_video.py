"""
RA-HFRL — manually stitch a saved frames folder into an MP4.

If a --live run gets interrupted (Ctrl+C, crash, closed
terminal) before it finishes, the individual PNG frames from
LiveDashboard are still safe on disk under
figures/study_<name>/live_training_frames/frame_000000.png, frame_000001.png, ... - this
script combines them into a video after the fact, no need to re-run
the whole simulation.

Usage:
    python3 scripts/stitch_video.py figures/live_training_frames --fps 2 --out figures/live_training.mp4
"""
import argparse
import subprocess
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", type=Path, help="folder containing frame_NNNNNN.png files")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=None,
                     help="output .mp4 path (default: <frames_dir without _frames suffix>.mp4)")
    args = ap.parse_args()

    frames = sorted(args.frames_dir.glob("frame_*.png"))
    if not frames:
        raise SystemExit(f"No frame_*.png files found in {args.frames_dir}")
    print(f"Found {len(frames)} frames.")

    out_path = args.out
    if out_path is None:
        name = args.frames_dir.name
        if name.endswith("_frames"):
            name = name[: -len("_frames")]
        out_path = args.frames_dir.parent / f"{name}.mp4"

    pattern = str(args.frames_dir / "frame_%06d.png")
    cmd = ["ffmpeg", "-y", "-framerate", str(args.fps), "-i", pattern,
           "-pix_fmt", "yuv420p", str(out_path)]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ffmpeg failed:")
        print(result.stderr[-1500:])
        raise SystemExit(1)
    print(f"Wrote {out_path}  ({len(frames)} frames, {len(frames)/args.fps:.1f}s)")

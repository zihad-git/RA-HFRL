"""
RA-HFRL — Unified results logger

Every phase (packet simulation, CMI filtering, Tiny-DQN training, FedAvg rounds,
evaluation sweeps) should log through this ONE module so that all your
results end up in the same predictable folder layout:

    RA-HFRL/results/<phase_name>/<run_id>/
        config.json      -> hyperparameters / sim params for this run
        <table>.csv       -> one or more append-only tables (rows over time)
        summary.json      -> final numbers + wall-clock duration

Because every run is timestamped + seeded and every table is a plain CSV,
you can later load ANY of it with pandas and make line charts, bar charts,
pie charts, box plots, whatever your supervisor wants — nothing here is
tied to a specific plotting library.

USAGE
-----
    from ra_hfrl_logger import RunLogger

    log = RunLogger(phase="phase5_cmi_filter", seed=42,
                     config={"threshold": 0.05, "n_events": 1000})

    log.log_row("cmi_scores", {"event_id": 0, "cmi": 0.0084, "kept": False})
    log.log_scalar("training", step=10, name="loss", value=0.031)

    log.save_summary({"pct_retained": 34.2, "n_kept": 342})
    log.finish()

You can call log.log_row(...) as many times as you want across many
different table names — each becomes its own CSV in the run folder.
"""

from __future__ import annotations

import csv
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


class RunLogger:
    def __init__(
        self,
        phase: str,
        base_dir: str = None,
        run_name: Optional[str] = None,
        config: Optional[dict] = None,
        seed: Optional[int] = None,
        extra_tag: Optional[str] = None,
    ):
        """
        phase:      folder name for this phase, e.g. 'phase1_topology',
                    'phase5_cmi_filter', 'phase9_training', 'phase13_fedavg'
        base_dir:   defaults to RA-HFRL/results, computed relative to the
                    project root (parent of pytorch/, where this file now
                    lives) - NOT relative to this file's own directory.
                    BUGFIX: this used to be Path(__file__).resolve().parent,
                    which correctly meant "results/" back when this file
                    itself lived in results/. After moving this file to
                    pytorch/ (so `rm -rf results` can never again delete
                    the module itself - see README changelog), that same
                    expression would have silently started writing every
                    run's output to pytorch/full_simulation/... instead of
                    results/full_simulation/... - a real regression caught
                    by actually re-running the full pipeline after the
                    move, not just checking that imports worked.
        run_name:   override the auto-generated run id if you want a fixed name
        config:     dict of hyperparameters/sim params, dumped to config.json
        seed:       random seed used for this run (kept in folder name + config)
        extra_tag:  short free-text tag appended to the run id, e.g. 'nodes60'
        """
        if base_dir is None:
            base_dir = Path(__file__).resolve().parent.parent / "results"
        self.base_dir = Path(base_dir)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        parts = [ts]
        if seed is not None:
            parts.append(f"seed{seed}")
        if extra_tag:
            parts.append(str(extra_tag))
        self.run_id = run_name or "_".join(parts) + "_" + uuid.uuid4().hex[:6]

        self.phase = phase
        self.seed = seed
        self.dir = self.base_dir / phase / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)

        self.start_time = time.time()
        self._fieldnames: dict[str, list[str]] = {}

        merged_config = dict(config or {})
        merged_config.setdefault("phase", phase)
        merged_config.setdefault("seed", seed)
        merged_config.setdefault("run_id", self.run_id)
        merged_config.setdefault("started_at", datetime.now().isoformat())
        self.save_config(merged_config)

        # Also append a one-line pointer into a phase-level index so you can
        # see every run of this phase at a glance without opening folders.
        index_path = self.base_dir / phase / "_run_index.csv"
        is_new = not index_path.exists()
        with self._open_with_retry(index_path, "a", newline="") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(["run_id", "seed", "started_at", "config_path"])
            w.writerow([self.run_id, seed, merged_config["started_at"],
                        str(self.dir / "config.json")])

    # ---------------------------------------------------------------- #
    @staticmethod
    def _open_with_retry(path, mode, newline=None, retries=5, base_delay=0.05):
        """
        Open a file, retrying on transient permission/lock errors.

        On Windows drives mounted into WSL (/mnt/c, /mnt/f, etc.), rapid
        small file writes occasionally hit a brief PermissionError from
        Windows Defender or a sync client (OneDrive etc.) momentarily
        locking the file. This is transient, not a real permissions
        problem - the fix is a short retry with exponential backoff
        rather than crashing the whole run over one flaky write.

        If you hit this repeatedly even with retries, move the project
        to native WSL storage (e.g. ~/RA-HFRL instead of /mnt/f/...) -
        it's both faster and immune to this class of issue entirely.
        """
        last_err = None
        for attempt in range(retries):
            try:
                return open(path, mode, newline=newline)
            except PermissionError as e:
                last_err = e
                time.sleep(base_delay * (2 ** attempt))
        raise last_err

    def save_config(self, config: dict) -> None:
        with self._open_with_retry(self.dir / "config.json", "w") as f:
            json.dump(config, f, indent=2, default=str)

    def log_row(self, table_name: str, row: dict) -> None:
        """
        Append one row to <table_name>.csv inside this run's folder.
        Automatically writes the header on first use. If you log a row
        with new keys later, they're added as extra columns from then on
        (existing rows just show blank for the new column).
        """
        path = self.dir / f"{table_name}.csv"
        row = {**row, "_wall_time_sec": round(time.time() - self.start_time, 4)}

        fieldnames = self._fieldnames.get(table_name)
        file_exists = path.exists()
        if fieldnames is None:
            if file_exists:
                with self._open_with_retry(path, "r", newline="") as f:
                    fieldnames = next(csv.reader(f))
            else:
                fieldnames = list(row.keys())
            self._fieldnames[table_name] = fieldnames

        new_keys = [k for k in row.keys() if k not in fieldnames]
        if new_keys:
            old_fieldnames = fieldnames
            fieldnames = fieldnames + new_keys
            self._fieldnames[table_name] = fieldnames
            if file_exists:
                # BUGFIX: this used to be a no-op ("pass") that updated
                # self._fieldnames in memory but never touched the actual
                # file on disk - so the CSV's header still only declared
                # the OLD (shorter) column list, while subsequent rows
                # below would be appended with MORE values than the header
                # declares, producing a malformed/ragged CSV that pandas
                # can misparse or shift columns on. Now actually rewrites
                # the file: reads every existing row, re-writes them under
                # the new (extended) header with blank values for the new
                # columns, so the file stays a valid, aligned CSV.
                with self._open_with_retry(path, "r", newline="") as f:
                    existing_rows = list(csv.DictReader(f, fieldnames=old_fieldnames))
                    existing_rows = existing_rows[1:]  # DictReader with explicit
                                                        # fieldnames re-reads the
                                                        # header line as data - drop it
                with self._open_with_retry(path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                    writer.writeheader()
                    for r in existing_rows:
                        writer.writerow(r)

        with self._open_with_retry(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


    def log_rows(self, table_name: str, rows: list) -> None:
        """Append MANY rows to <table_name>.csv with a single file open (much
        faster than calling log_row() thousands of times). Rows should share
        the same keys; if a row has unknown keys, falls back to log_row()
        (which safely extends the header)."""
        if not rows:
            return
        path = self.dir / f"{table_name}.csv"
        fieldnames = self._fieldnames.get(table_name)
        if fieldnames is None and not path.exists():
            fieldnames = list(rows[0].keys()) + ["_wall_time_sec"]
            self._fieldnames[table_name] = fieldnames
            write_header = True
        elif fieldnames is None:
            for r in rows:
                self.log_row(table_name, r)
            return
        else:
            write_header = False
        known = set(fieldnames)
        if any(k not in known for r in rows for k in r.keys()):
            for r in rows:
                self.log_row(table_name, r)
            return
        wall = round(time.time() - self.start_time, 4)
        with self._open_with_retry(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                w.writeheader()
            for r in rows:
                w.writerow({**r, "_wall_time_sec": wall})

    def log_scalar(self, table_name: str, step: Any, name: str, value: Any, **extra) -> None:
        """Convenience wrapper for time-series metrics (loss, reward, TD-error, etc.)."""
        row = {"step": step, "metric": name, "value": value}
        row.update(extra)
        self.log_row(table_name, row)

    def save_summary(self, summary: dict) -> None:
        summary = dict(summary)
        summary.setdefault("duration_sec", round(time.time() - self.start_time, 3))
        summary.setdefault("finished_at", datetime.now().isoformat())
        with self._open_with_retry(self.dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)

    def finish(self, summary: Optional[dict] = None) -> str:
        """Call at the end of a run. Returns the run folder path."""
        self.save_summary(summary or {})
        return str(self.dir)

    def path(self) -> Path:
        return self.dir


def load_phase_runs(phase: str, base_dir: str = None, require_summary: bool = True):
    """
    Helper for your later analysis/report notebook: loads every run's
    config.json + summary.json for a given phase into a pandas DataFrame
    (one row per run) so you can compare across seeds/params easily.

    require_summary: BUGFIX - this used to include EVERY subdirectory as
    a row regardless of whether summary.json existed, meaning a run that
    was interrupted (Ctrl+C, crash, killed mid-training - e.g. leftover
    from an earlier manual test that never finished) silently contributed
    a row with NaN for every metric column. Downstream, aggregate_and_report()
    counted these incomplete rows in n_seeds (e.g. reporting "7 seeds" for
    a condition that only ever completed 5), and the paired significance
    test's mean_diff/p-value calculations silently became NaN the moment
    ANY row in the merge had a missing value - producing a significance.txt
    full of "mean_diff=nan p=nan" with no warning that anything was wrong.
    Default is now to SKIP incomplete runs (any directory missing
    summary.json) and print how many were skipped and why, so a leftover
    interrupted run from earlier testing can never silently corrupt later
    statistics again. Pass require_summary=False to restore the old
    include-everything behavior (e.g. for debugging an incomplete run's
    partial CSVs directly).

    Requires pandas (only imported here, not at module load time, so this
    file has zero hard dependencies for the logging path itself).
    """
    import pandas as pd

    if base_dir is None:
        # BUGFIX: same issue as RunLogger.__init__ above - must resolve to
        # RA-HFRL/results regardless of where this module file itself
        # lives (it moved from results/ to pytorch/).
        base_dir = Path(__file__).resolve().parent.parent / "results"
    phase_dir = Path(base_dir) / phase
    rows = []
    n_skipped_incomplete = 0
    if not phase_dir.exists():
        return pd.DataFrame()
    for run_dir in sorted(phase_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg_path = run_dir / "config.json"
        summ_path = run_dir / "summary.json"
        if require_summary and not summ_path.exists():
            n_skipped_incomplete += 1
            continue
        row = {"run_dir": str(run_dir)}
        if cfg_path.exists():
            row.update({f"cfg_{k}": v for k, v in json.load(open(cfg_path)).items()})
        if summ_path.exists():
            row.update({f"summary_{k}": v for k, v in json.load(open(summ_path)).items()})
        rows.append(row)
    if n_skipped_incomplete:
        print(f"  Note: skipped {n_skipped_incomplete} incomplete run(s) in {phase} "
              f"(missing summary.json - likely an interrupted/crashed run from "
              f"earlier testing). Delete these folders manually if you want them "
              f"gone permanently, or pass require_summary=False to include them anyway.")
    return pd.DataFrame(rows)

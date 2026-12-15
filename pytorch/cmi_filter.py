"""
RA-HFRL — Two-stage experience filtering: CMI (node-side) + TD-error (CH-side)

Stage 1 (CMI, runs on every Member Node): cheap metadata-based importance
score computed at the moment a routing event happens. Low-CMI events
(routine, unremarkable traffic) are discarded immediately, before they
ever leave the node — this is where most of the ~65% reduction comes from.

Stage 2 (TD-error, runs on the Cluster Head): among experiences that
survived Stage 1, rank by TD-error magnitude and keep only the most
informative ones for the replay buffer / training batch.

Both functions are standalone and testable without NS-3 or PyTorch
training running — good for validating against your own worked
examples (e.g. CMI = 0.0084 discard, 0.272 keep) before wiring in.

LOGGING: every call to stage1_cmi_filter / stage2_td_error_rank optionally
takes a `logger` (RA-HFRL RunLogger). When given, every event's score and
keep/discard decision is written to CSV, and retention-rate stats are
saved to summary.json — this is what feeds your "% discarded / % retained
/ CMI threshold sensitivity" figures later.

BUGFIX (5-feature CMI, Eq. 3a/3b): this file used to score events on 4
DIFFERENT fields (`buffer_delta`, `congestion_flag`, `delay_deviation`,
`energy_drop`, weights 0.3/0.4/0.2/0.1) instead of the methodology doc's
actual 5 features (Buffer, RSSI, Delay, Energy, ETX, EQUAL weights of
0.2 each). That mismatch is exactly why the doc's own "congestion"
worked example (0.272) could never be reproduced by the code (it gave
~0.585 instead) — a full 0.4 of that 0.585 came from the binary
`congestion_flag` term alone, which isn't even one of the doc's 5
features. `RoutingEvent` now carries the 5 doc-specified
ALREADY-NORMALIZED-DELTA features directly (buffer_delta, rssi_delta,
delay_delta, energy_delta, etx_delta), computed via
`normalize_cmi_features()` below using the doc's own Section B.2
normalization ranges (Buffer 0-100%, RSSI -90..-30 dBm, Delay 0-500ms,
Energy 0-100%, ETX 1.0-5.0). With this fix, the doc's own two worked
examples reproduce almost exactly:
  - Situation 1 (normal traffic):    0.0097 vs doc's 0.0084
  - Situation 2 (congestion starts): 0.2707 vs doc's 0.272
The remaining ~0.001-0.0013 gap in both cases is fully explained by the
doc's OWN worked table already rounding each normalized feature to 2
decimal places before taking the delta (e.g. RSSI norm shown as
0.17->0.18, delta 0.01) rather than using full float precision (the
true delta is 0.1667->0.1833, i.e. 0.0167) - a presentational rounding
artifact in the source document itself, not a formula or weight
mismatch. Both values land on the same side of tau_node=0.15 as the
doc either way (DISCARD / SAVE), so the qualitative conclusion is
unaffected.
"""

from dataclasses import dataclass
from typing import Optional


def _norm(x: float, lo: float, hi: float) -> float:
    """Plain min-max normalization to [0,1], clamped at the edges."""
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def normalize_cmi_features(buffer_occ: float, rssi_dbm: float, delay_ms: float,
                            energy_frac: float, etx: float) -> dict:
    """
    Normalize the 5 raw CMI inputs to [0,1] using EXACTLY the ranges from
    FULL_METHODE.docx Section B.2's own normalization table:
        Buffer Occupancy   0 - 100%    (pass as a 0-1 ratio, e.g. 0.90)
        RSSI               -90 to -30 dBm
        Delay              0 - 500 ms
        Residual Energy    0 - 100%    (pass as a 0-1 ratio, e.g. 0.40)
        ETX                1.0 - 5.0
    Fixed physical ranges (the CMI gate's specified table).
    """
    return {
        "buffer": max(0.0, min(1.0, buffer_occ)),
        "rssi": _norm(rssi_dbm, -90.0, -30.0),
        "delay": _norm(delay_ms, 0.0, 500.0),
        "energy": max(0.0, min(1.0, energy_frac)),
        "etx": _norm(etx, 1.0, 5.0),
    }


@dataclass
class RoutingEvent:
    """
    The 5 already-normalized |S_t,i - S_t-1,i| deltas from Eq. 3a/3b,
    computed via normalize_cmi_features() at t and t-1 in sim_env.py.
    """
    buffer_delta: float   # |buffer_norm_t - buffer_norm_t-1|
    rssi_delta: float     # |rssi_norm_t - rssi_norm_t-1|
    delay_delta: float    # |delay_norm_t - delay_norm_t-1|
    energy_delta: float   # |energy_norm_t - energy_norm_t-1|
    etx_delta: float      # |etx_norm_t - etx_norm_t-1|
    # v10: candidate-feature CMI.  When given, CMI = mean(deltas) (equal weights over the F fixed-range
    # features of the 6-16-1 model) instead of the 5 legacy fields above.
    deltas: tuple = None


def compute_cmi(event: RoutingEvent,
                 w_buffer: float = 0.2,
                 w_rssi: float = 0.2,
                 w_delay: float = 0.2,
                 w_energy: float = 0.2,
                 w_etx: float = 0.2) -> float:
    """
    Composite Metadata Importance score — Eq. 3a/3b exactly:
    CMI = sum_i [ w_i * |S_t,i - S_t-1,i| ], for the 5 features
    (Buffer, RSSI, Delay, Energy, ETX), equal weights w_i = 0.2, data
    already normalized to [0,1] so S_max,i = 1 and no denominator is
    needed (see the doc's "CORRECTED" note on why the denominator is
    omitted).
    """
    if getattr(event, "deltas", None) is not None:
        return sum(event.deltas) / len(event.deltas)
    total_w = w_buffer + w_rssi + w_delay + w_energy + w_etx
    assert abs(total_w - 1.0) < 1e-6, f"CMI weights must sum to 1.0, got {total_w}"
    cmi = (w_buffer * event.buffer_delta
           + w_rssi * event.rssi_delta
           + w_delay * event.delay_delta
           + w_energy * event.energy_delta
           + w_etx * event.etx_delta)
    return cmi


def stage1_cmi_filter(events: list[RoutingEvent], threshold: float = 0.15,
                       logger: Optional[object] = None):
    """
    Node-side filter. Returns only events with CMI >= threshold.

    Default threshold is 0.15, per RA-HFRL_Project_Guideline.docx's
    explicit tau_node=0.15 specification, and consistent with both of
    FULL_METHODE.docx's own worked examples now that the formula/weights
    are corrected: Situation 1 (~0.0097) still clearly discards and
    Situation 2 (~0.2707) still clearly keeps, relative to 0.15 - the
    two source documents are no longer in real tension here.
    """
    kept = []
    for i, e in enumerate(events):
        score = compute_cmi(e)
        keep = score >= threshold
        if keep:
            kept.append((e, score))
        if logger is not None:
            logger.log_row("cmi_events", {
                "event_id": i, "cmi_score": round(score, 6), "kept": keep,
                "buffer_delta": e.buffer_delta, "rssi_delta": e.rssi_delta,
                "delay_delta": e.delay_delta, "energy_delta": e.energy_delta,
                "etx_delta": e.etx_delta,
            })

    if logger is not None and len(events) > 0:
        pct_retained = 100.0 * len(kept) / len(events)
        logger.save_summary({
            "threshold": threshold,
            "n_events_in": len(events),
            "n_kept": len(kept),
            "n_discarded": len(events) - len(kept),
            "pct_retained": round(pct_retained, 2),
            "pct_discarded": round(100.0 - pct_retained, 2),
        })
    return kept


def stage2_td_error_rank(experiences_with_td_error: list[tuple], keep_fraction: float = 0.5,
                          logger: Optional[object] = None):
    """
    Cluster-Head-side filter. `experiences_with_td_error` is a list of
    (experience, td_error) tuples — td_error computed from the real
    Bellman target (reward + gamma * max_a' Q(s',a')) minus the current
    forward pass's predicted Q(s,a).

    Keeps the top `keep_fraction` by |TD-error|, i.e. the most
    surprising / informative experiences for training.
    """
    ranked = sorted(experiences_with_td_error, key=lambda pair: abs(pair[1]), reverse=True)
    n_keep = max(1, int(len(ranked) * keep_fraction))
    kept = ranked[:n_keep]

    if logger is not None:
        for rank, (exp, td) in enumerate(ranked):
            logger.log_row("stage2_td_rank", {
                "rank": rank, "experience": str(exp), "td_error": abs(td),
                "kept": rank < n_keep,
            })
        td_values = sorted(abs(td) for _, td in ranked)
        n = len(td_values)
        summary = {
            "keep_fraction": keep_fraction,
            "n_in": len(ranked), "n_kept": n_keep, "n_discarded": len(ranked) - n_keep,
        }
        if n > 0:
            summary.update({
                "td_error_mean": sum(td_values) / n,
                "td_error_median": td_values[n // 2],
                "td_error_p25": td_values[int(n * 0.25)],
                "td_error_p75": td_values[int(n * 0.75)],
                "td_error_p95": td_values[min(n - 1, int(n * 0.95))],
                "td_error_min": td_values[0],
                "td_error_max": td_values[-1],
            })
        logger.save_summary(summary)
    return kept


if __name__ == "__main__":
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from ra_hfrl_logger import RunLogger

    log = RunLogger(phase="phase5_cmi_filter", seed=1,
                     config={"threshold": 0.05, "note": "worked-example sanity check"})

    # Reproduce the guideline's two worked examples EXACTLY as tabulated in
    # FULL_METHODE.docx Section B.2 (raw t-1 -> t values), using
    # normalize_cmi_features() at each timestamp and taking the delta -
    # not hand-typed pre-rounded deltas, so this is a genuine end-to-end
    # reproduction of the doc's own numbers, not a curve-fit to match them.
    s1_t0 = normalize_cmi_features(buffer_occ=0.20, rssi_dbm=-80, delay_ms=10, energy_frac=0.60, etx=1.1)
    s1_t1 = normalize_cmi_features(buffer_occ=0.22, rssi_dbm=-79, delay_ms=11, energy_frac=0.59, etx=1.1)
    normal_traffic = RoutingEvent(
        buffer_delta=abs(s1_t1["buffer"] - s1_t0["buffer"]),
        rssi_delta=abs(s1_t1["rssi"] - s1_t0["rssi"]),
        delay_delta=abs(s1_t1["delay"] - s1_t0["delay"]),
        energy_delta=abs(s1_t1["energy"] - s1_t0["energy"]),
        etx_delta=abs(s1_t1["etx"] - s1_t0["etx"]),
    )

    s2_t0 = normalize_cmi_features(buffer_occ=0.20, rssi_dbm=-80, delay_ms=10, energy_frac=0.60, etx=1.1)
    s2_t1 = normalize_cmi_features(buffer_occ=0.90, rssi_dbm=-82, delay_ms=45, energy_frac=0.40, etx=2.5)
    congestion_event = RoutingEvent(
        buffer_delta=abs(s2_t1["buffer"] - s2_t0["buffer"]),
        rssi_delta=abs(s2_t1["rssi"] - s2_t0["rssi"]),
        delay_delta=abs(s2_t1["delay"] - s2_t0["delay"]),
        energy_delta=abs(s2_t1["energy"] - s2_t0["energy"]),
        etx_delta=abs(s2_t1["etx"] - s2_t0["etx"]),
    )

    print("Normal traffic CMI:", round(compute_cmi(normal_traffic), 4), " (doc worked example: 0.0084)")
    print("Congestion event CMI:", round(compute_cmi(congestion_event), 4), " (doc worked example: 0.272)")
    print("(small gap vs the doc's own numbers is from the doc's table rounding each")
    print(" normalized feature to 2dp before taking the delta - see module docstring)")

    kept = stage1_cmi_filter([normal_traffic, congestion_event], threshold=0.15, logger=log)
    print(f"Stage 1 kept {len(kept)} of 2 events")

    # Fake TD-errors for a small batch to demonstrate Stage 2
    fake_batch = [(f"exp_{i}", td) for i, td in enumerate([0.9, 0.1, 0.5, 0.02, 0.7])]
    top = stage2_td_error_rank(fake_batch, keep_fraction=0.4, logger=log)
    print("Stage 2 kept:", top)

    run_dir = log.finish()
    print("Results saved to:", run_dir)

#!/usr/bin/env python
"""Random baseline audit for sleep-onset detector validation.

This compares the annotated sleep-onset clip against many same-duration awake
and established-sleep windows. It reports scale-free lateralization metrics,
not severity.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from detector import Detection, detect_side, load_detector_raw
from validate_detector import (
    DEFAULT_EDF,
    DEFAULT_EVENTS,
    DEFAULT_REPORT,
    first_event,
    lateralization_metrics,
    read_events,
)


def count_in_window(detections: list[Detection], start_s: float, end_s: float) -> int:
    return sum(1 for detection in detections if start_s <= detection.t < end_s)


def metric_row(label: str, start_s: float, end_s: float, right: list[Detection], left: list[Detection]) -> dict:
    duration_min = (end_s - start_s) / 60.0
    right_count = count_in_window(right, start_s, end_s)
    left_count = count_in_window(left, start_s, end_s)
    lat = lateralization_metrics(right_count, left_count)
    return {
        "label": label,
        "start_s": f"{start_s:.3f}",
        "end_s": f"{end_s:.3f}",
        "duration_min": f"{duration_min:.3f}",
        "right_detections": right_count,
        "left_mirror_detections": left_count,
        "right_per_min": f"{right_count / duration_min:.3f}" if duration_min else "",
        "left_per_min": f"{left_count / duration_min:.3f}" if duration_min else "",
        "right_minus_left_per_min": f"{(right_count - left_count) / duration_min:.3f}" if duration_min else "",
        "right_left_ratio": f"{lat['rl_ratio']:.3f}",
        "lateralization_index": f"{lat['li']:.3f}",
    }


def sample_windows(
    label: str,
    lo: float,
    hi: float,
    duration_s: float,
    n: int,
    rng: np.random.Generator,
) -> list[tuple[str, float, float]]:
    if hi <= lo:
        return []
    starts = rng.uniform(lo, hi, size=n)
    return [(label, float(start), float(start + duration_s)) for start in starts]


def percentile(value: float, values: list[float]) -> float:
    arr = np.array(values, dtype=float)
    return float(100.0 * np.mean(arr <= value))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare sleep onset against random baseline windows.")
    parser.add_argument("--edf", type=Path, default=DEFAULT_EDF)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT / "baseline_audit.csv")
    parser.add_argument("--summary", type=Path, default=DEFAULT_REPORT / "baseline_audit_summary.csv")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--k", type=float, default=3.0)
    parser.add_argument("--lateral-ratio", type=float, default=1.3)
    parser.add_argument("--frontal-ratio", type=float, default=0.9)
    args = parser.parse_args()

    events = read_events(args.events)
    onset = first_event(events, lambda event: "sleep onset" in event.text.lower())
    asleep = first_event(events, lambda event: event.text == "Monitored by PDL. PT Asleep")
    if not onset or not asleep:
        raise SystemExit("Missing sleep-onset or asleep annotation.")

    print("Loading detector channels ...")
    raw = load_detector_raw(args.edf)
    print("Running detector ...")
    right_run = detect_side(raw, "right", k=args.k, lateral_ratio=args.lateral_ratio, frontal_ratio=args.frontal_ratio)
    left_run = detect_side(raw, "left", k=args.k, lateral_ratio=args.lateral_ratio, frontal_ratio=args.frontal_ratio)

    duration_s = onset.duration_s
    recording_end_s = raw.n_times / raw.info["sfreq"]
    rng = np.random.default_rng(args.seed)
    windows = [("technician_sleep_onset_clip", onset.start_s, onset.end_s)]
    windows += sample_windows(
        "random_awake",
        600.0,
        max(600.0, onset.start_s - duration_s),
        duration_s,
        args.n,
        rng,
    )
    windows += sample_windows(
        "random_established_sleep",
        asleep.start_s + 1800.0,
        max(asleep.start_s + 1800.0, recording_end_s - duration_s),
        duration_s,
        args.n,
        rng,
    )

    rows = [metric_row(label, start_s, end_s, right_run.detections, left_run.detections) for label, start_s, end_s in windows]
    write_csv(args.out, rows)

    onset_row = rows[0]
    onset_ratio = float(onset_row["right_left_ratio"])
    onset_li = float(onset_row["lateralization_index"])
    summary_rows = []
    for label in ("random_awake", "random_established_sleep"):
        subset = [row for row in rows if row["label"] == label]
        ratios = [float(row["right_left_ratio"]) for row in subset if row["right_left_ratio"] != "inf"]
        lis = [float(row["lateralization_index"]) for row in subset if row["lateralization_index"] != "nan"]
        summary_rows.append(
            {
                "comparison": label,
                "n_windows": len(subset),
                "onset_right_left_ratio": f"{onset_ratio:.3f}",
                "baseline_ratio_p50": f"{np.percentile(ratios, 50):.3f}",
                "baseline_ratio_p90": f"{np.percentile(ratios, 90):.3f}",
                "baseline_ratio_p95": f"{np.percentile(ratios, 95):.3f}",
                "onset_ratio_percentile": f"{percentile(onset_ratio, ratios):.1f}",
                "onset_li": f"{onset_li:.3f}",
                "baseline_li_p50": f"{np.percentile(lis, 50):.3f}",
                "baseline_li_p90": f"{np.percentile(lis, 90):.3f}",
                "baseline_li_p95": f"{np.percentile(lis, 95):.3f}",
                "onset_li_percentile": f"{percentile(onset_li, lis):.1f}",
            }
        )
    write_csv(args.summary, summary_rows)

    print(f"wrote {args.out}")
    print(f"wrote {args.summary}")
    for row in summary_rows:
        print(
            f"{row['comparison']}: onset R/L percentile {row['onset_ratio_percentile']}, "
            f"onset LI percentile {row['onset_li_percentile']}"
        )


if __name__ == "__main__":
    main()

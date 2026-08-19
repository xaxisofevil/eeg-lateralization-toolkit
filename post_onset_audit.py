#!/usr/bin/env python
"""Audit detector lateralization in post-sleep-onset clinical windows.

The clinical question is whether the 1-2 hour period after sleep onset differs
from other periods. This script reports scale-free lateralization metrics and
same-duration random baselines. It does not compute severity.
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


def anchored_windows(anchor_label: str, anchor_s: float, duration_s: float) -> list[tuple[str, float, float]]:
    out = []
    for start_h, end_h in ((0, 1), (1, 2), (2, 3)):
        start_s = anchor_s + start_h * 3600.0
        end_s = anchor_s + end_h * 3600.0
        out.append((f"{anchor_label}_{start_h}h_to_{end_h}h", start_s, end_s))
    out.append((f"{anchor_label}_target_1h_to_2h", anchor_s + 3600.0, anchor_s + 3600.0 + duration_s))
    return out


def summarize_target(
    target: dict,
    baseline_rows: list[dict],
    comparison: str,
) -> dict:
    target_ratio = float(target["right_left_ratio"])
    target_li = float(target["lateralization_index"])
    ratios = [float(row["right_left_ratio"]) for row in baseline_rows if row["right_left_ratio"] != "inf"]
    lis = [float(row["lateralization_index"]) for row in baseline_rows if row["lateralization_index"] != "nan"]
    return {
        "target": target["label"],
        "comparison": comparison,
        "n_windows": len(baseline_rows),
        "target_right_left_ratio": f"{target_ratio:.3f}",
        "baseline_ratio_p50": f"{np.percentile(ratios, 50):.3f}",
        "baseline_ratio_p90": f"{np.percentile(ratios, 90):.3f}",
        "baseline_ratio_p95": f"{np.percentile(ratios, 95):.3f}",
        "target_ratio_percentile": f"{percentile(target_ratio, ratios):.1f}",
        "target_li": f"{target_li:.3f}",
        "baseline_li_p50": f"{np.percentile(lis, 50):.3f}",
        "baseline_li_p90": f"{np.percentile(lis, 90):.3f}",
        "baseline_li_p95": f"{np.percentile(lis, 95):.3f}",
        "target_li_percentile": f"{percentile(target_li, lis):.1f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit 1-2h post-sleep-onset detector lateralization.")
    parser.add_argument("--edf", type=Path, default=DEFAULT_EDF)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT / "post_onset_audit.csv")
    parser.add_argument("--summary", type=Path, default=DEFAULT_REPORT / "post_onset_audit_summary.csv")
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

    recording_end_s = raw.n_times / raw.info["sfreq"]
    target_duration_s = 3600.0
    rng = np.random.default_rng(args.seed)
    windows = []
    windows.extend(anchored_windows("tech_sleep_onset_start", onset.start_s, target_duration_s))
    windows.extend(anchored_windows("first_asleep_marker", asleep.start_s, target_duration_s))
    windows.extend(
        sample_windows(
            "random_awake_1h",
            600.0,
            max(600.0, onset.start_s - target_duration_s),
            target_duration_s,
            args.n,
            rng,
        )
    )
    windows.extend(
        sample_windows(
            "random_established_sleep_1h",
            asleep.start_s + 1800.0,
            max(asleep.start_s + 1800.0, recording_end_s - target_duration_s),
            target_duration_s,
            args.n,
            rng,
        )
    )

    rows = [metric_row(label, start_s, end_s, right_run.detections, left_run.detections) for label, start_s, end_s in windows]
    write_csv(args.out, rows)

    awake = [row for row in rows if row["label"] == "random_awake_1h"]
    sleep = [row for row in rows if row["label"] == "random_established_sleep_1h"]
    summary = []
    for target_label in ("tech_sleep_onset_start_target_1h_to_2h", "first_asleep_marker_target_1h_to_2h"):
        target = next(row for row in rows if row["label"] == target_label)
        summary.append(summarize_target(target, awake, "random_awake_1h"))
        summary.append(summarize_target(target, sleep, "random_established_sleep_1h"))
    write_csv(args.summary, summary)

    print(f"wrote {args.out}")
    print(f"wrote {args.summary}")
    for row in summary:
        print(
            f"{row['target']} vs {row['comparison']}: "
            f"R/L percentile {row['target_ratio_percentile']}, "
            f"LI percentile {row['target_li_percentile']}"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Sweep detector settings for validation.

The output compares detection volume, mark matching, null matching, and
sleep-onset window counts. It is a validation aid, not a clinical report.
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
    exact_right_marks,
    lateralization_metrics,
    null_match_summary,
    read_events,
    related_right_marks,
    sleep_onset_windows,
)


def parse_floats(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def count_in_window(detections: list[Detection], start_s: float, end_s: float) -> int:
    return sum(1 for detection in detections if start_s <= detection.t < end_s)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep detector validation settings.")
    parser.add_argument("--edf", type=Path, default=DEFAULT_EDF)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT / "parameter_sweep.csv")
    parser.add_argument("--k-values", default="3,4,5,6,8,10")
    parser.add_argument("--lateral-ratios", default="1.3,1.5,2.0")
    parser.add_argument("--frontal-ratio", type=float, default=0.9)
    parser.add_argument("--clip-pad", type=float, default=1.0)
    parser.add_argument("--point-pad", type=float, default=2.0)
    parser.add_argument("--null-iterations", type=int, default=100)
    parser.add_argument("--null-seed", type=int, default=20260716)
    args = parser.parse_args()

    events = read_events(args.events)
    exact = exact_right_marks(events)
    related = related_right_marks(events)
    windows = sleep_onset_windows(events)

    print("Loading detector channels ...")
    raw = load_detector_raw(args.edf)
    duration_s = raw.n_times / raw.info["sfreq"]
    duration_min = duration_s / 60.0
    print(f"Loaded {len(raw.ch_names)} channels, {duration_min:.1f} min")

    rows = []
    for k in parse_floats(args.k_values):
        for lateral_ratio in parse_floats(args.lateral_ratios):
            print(f"Running K={k:g}, lateral={lateral_ratio:g} ...")
            right = detect_side(
                raw,
                "right",
                k=k,
                lateral_ratio=lateral_ratio,
                frontal_ratio=args.frontal_ratio,
            )
            left = detect_side(
                raw,
                "left",
                k=k,
                lateral_ratio=lateral_ratio,
                frontal_ratio=args.frontal_ratio,
            )
            exact_null = null_match_summary(
                right.detections,
                exact,
                duration_s=duration_s,
                clip_pad_s=args.clip_pad,
                point_pad_s=args.point_pad,
                iterations=args.null_iterations,
                seed=args.null_seed,
            )
            related_null = null_match_summary(
                right.detections,
                related,
                duration_s=duration_s,
                clip_pad_s=args.clip_pad,
                point_pad_s=args.point_pad,
                iterations=args.null_iterations,
                seed=args.null_seed + 1,
            )

            base = {
                "k": k,
                "lateral_ratio": lateral_ratio,
                "frontal_ratio": args.frontal_ratio,
                "right_detections": len(right.detections),
                "right_per_min": f"{len(right.detections) / duration_min:.3f}",
                "left_detections": len(left.detections),
                "left_per_min": f"{len(left.detections) / duration_min:.3f}",
                "exact_hits": f"{exact_null['observed']:.0f}",
                "exact_total": len(exact),
                "exact_null_p50": f"{exact_null['null_p50']:.0f}",
                "exact_null_p95": f"{exact_null['null_p95']:.0f}",
                "related_hits": f"{related_null['observed']:.0f}",
                "related_total": len(related),
                "related_null_p50": f"{related_null['null_p50']:.0f}",
                "related_null_p95": f"{related_null['null_p95']:.0f}",
            }
            for name, start_s, end_s in windows:
                dur_min = (end_s - start_s) / 60.0
                r_count = count_in_window(right.detections, start_s, end_s)
                l_count = count_in_window(left.detections, start_s, end_s)
                lat = lateralization_metrics(r_count, l_count)
                base[f"{name}_right_per_min"] = f"{r_count / dur_min:.3f}"
                base[f"{name}_left_per_min"] = f"{l_count / dur_min:.3f}"
                base[f"{name}_r_minus_l_per_min"] = f"{(r_count - l_count) / dur_min:.3f}"
                base[f"{name}_right_left_ratio"] = f"{lat['rl_ratio']:.3f}"
                base[f"{name}_lateralization_index"] = f"{lat['li']:.3f}"
            rows.append(base)

    write_csv(args.out, rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

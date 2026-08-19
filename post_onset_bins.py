#!/usr/bin/env python
"""Binned audit around sleep onset and the 1-2h clinical window.

This slices the recording into small bins around sleep onset so brief peaks are
not hidden by hour-level averaging. It reports detector lateralization and
technician annotations per bin. It does not compute clinical severity.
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
    Event,
    first_event,
    lateralization_metrics,
    read_events,
)


def count_in_window(detections: list[Detection], start_s: float, end_s: float) -> int:
    return sum(1 for detection in detections if start_s <= detection.t < end_s)


def events_in_window(events: list[Event], start_s: float, end_s: float) -> list[Event]:
    return [
        event
        for event in events
        if event.start_s < end_s and max(event.end_s, event.start_s) >= start_s
    ]


def compact_event_text(events: list[Event]) -> str:
    seen = []
    for event in events:
        text = event.text.strip()
        if text and text not in seen:
            seen.append(text)
    return " | ".join(seen)


def bin_rows(
    anchor_label: str,
    anchor_s: float,
    events: list[Event],
    right: list[Detection],
    left: list[Detection],
    *,
    start_offset_s: float,
    end_offset_s: float,
    bin_s: float,
) -> list[dict]:
    rows = []
    starts = np.arange(anchor_s + start_offset_s, anchor_s + end_offset_s, bin_s)
    for idx, start_s in enumerate(starts):
        end_s = start_s + bin_s
        midpoint_offset_min = ((start_s + end_s) / 2.0 - anchor_s) / 60.0
        duration_min = bin_s / 60.0
        right_count = count_in_window(right, start_s, end_s)
        left_count = count_in_window(left, start_s, end_s)
        lat = lateralization_metrics(right_count, left_count)
        bin_events = events_in_window(events, start_s, end_s)
        rows.append(
            {
                "anchor": anchor_label,
                "bin_index": idx,
                "start_s": f"{start_s:.3f}",
                "end_s": f"{end_s:.3f}",
                "midpoint_offset_min": f"{midpoint_offset_min:.3f}",
                "right_detections": right_count,
                "left_mirror_detections": left_count,
                "right_per_min": f"{right_count / duration_min:.3f}",
                "left_per_min": f"{left_count / duration_min:.3f}",
                "right_minus_left_per_min": f"{(right_count - left_count) / duration_min:.3f}",
                "right_left_ratio": f"{lat['rl_ratio']:.3f}",
                "lateralization_index": f"{lat['li']:.3f}",
                "tech_event_count": len(bin_events),
                "tech_events": compact_event_text(bin_events),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_bins(path: Path, rows: list[dict], anchor: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = [row for row in rows if row["anchor"] == anchor]
    x = np.array([float(row["midpoint_offset_min"]) for row in subset])
    right_rate = np.array([float(row["right_per_min"]) for row in subset])
    left_rate = np.array([float(row["left_per_min"]) for row in subset])
    li = np.array([float(row["lateralization_index"]) for row in subset])
    ratio = np.array([
        float(row["right_left_ratio"]) if row["right_left_ratio"] != "inf" else np.nan
        for row in subset
    ])
    event_bins = [
        float(row["midpoint_offset_min"])
        for row in subset
        if int(row["tech_event_count"]) > 0
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(x, right_rate, color="#c0392b", lw=1.5, label="right detections/min")
    axes[0].plot(x, left_rate, color="#2c6fbb", lw=1.5, label="left mirror/min")
    axes[0].set_ylabel("events/min")
    axes[0].legend(frameon=False)

    axes[1].plot(x, ratio, color="#6c3483", lw=1.5)
    axes[1].axhline(1.0, color="#333333", lw=0.8, ls=":")
    axes[1].set_ylabel("R/L")

    axes[2].plot(x, li, color="#117864", lw=1.5)
    axes[2].axhline(0.0, color="#333333", lw=0.8, ls=":")
    axes[2].set_ylabel("LI")
    axes[2].set_xlabel("minutes from anchor")

    for ax in axes:
        ax.axvspan(60.0, 120.0, color="#000000", alpha=0.06)
        ax.axvline(0.0, color="#333333", lw=0.8, ls="--")
        for event_x in event_bins:
            ax.axvline(event_x, color="#999999", lw=0.5, alpha=0.35)
        ax.grid(True, axis="y", alpha=0.2)

    fig.suptitle(f"Binned detector audit around {anchor}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bin detector output around sleep onset.")
    parser.add_argument("--edf", type=Path, default=DEFAULT_EDF)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT / "post_onset_bins.csv")
    parser.add_argument("--plot-dir", type=Path, default=DEFAULT_REPORT / "post_onset_bins")
    parser.add_argument("--bin-min", type=float, default=5.0)
    parser.add_argument("--start-min", type=float, default=-30.0)
    parser.add_argument("--end-min", type=float, default=180.0)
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

    rows = []
    for anchor_label, anchor_s in (
        ("tech_sleep_onset_start", onset.start_s),
        ("first_asleep_marker", asleep.start_s),
    ):
        rows.extend(
            bin_rows(
                anchor_label,
                anchor_s,
                events,
                right_run.detections,
                left_run.detections,
                start_offset_s=args.start_min * 60.0,
                end_offset_s=args.end_min * 60.0,
                bin_s=args.bin_min * 60.0,
            )
        )
    write_csv(args.out, rows)
    plot_bins(args.plot_dir / "tech_sleep_onset_start_bins.png", rows, "tech_sleep_onset_start")
    plot_bins(args.plot_dir / "first_asleep_marker_bins.png", rows, "first_asleep_marker")

    print(f"wrote {args.out}")
    print(f"wrote {args.plot_dir / 'tech_sleep_onset_start_bins.png'}")
    print(f"wrote {args.plot_dir / 'first_asleep_marker_bins.png'}")


if __name__ == "__main__":
    main()

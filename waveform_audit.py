#!/usr/bin/env python
"""Peak-aligned waveform audit for detector validation.

This produces local figures and summary CSVs for selected windows. It compares
right detections, left mirror detections, and frontal/eye leads so detector
events can be checked for posterior morphology.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from detector import Detection, detect_side, get_channel_data
from validate_detector import DEFAULT_EDF, DEFAULT_REPORT, first_event, read_events


RIGHT = ("O2", "T6", "P4")
LEFT = ("O1", "T5", "P3")
FRONTAL = ("Fp1", "Fp2", "F3", "F4")
EYES = ("E1/Pg1", "E2/Pg2")
CHANNELS = RIGHT + LEFT + FRONTAL + EYES


def load_waveform_raw(path: Path):
    import mne

    needed = {
        "EEG O2-Cz", "EEG T6-Cz", "EEG P4-Cz",
        "EEG O1-Cz", "EEG T5-Cz", "EEG P3-Cz",
        "EEG Fp1-Cz", "EEG Fp2-Cz", "EEG F3-Cz", "EEG F4-Cz",
        "E1/Pg1-Cz", "E2/Pg2-Cz",
    }
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(path, include=sorted(needed), preload=True, verbose="ERROR")
    raw.filter(1.0, 40.0, verbose="ERROR")
    return raw


def window_definitions(events) -> list[tuple[str, float, float]]:
    onset = first_event(events, lambda event: "sleep onset" in event.text.lower())
    asleep = first_event(events, lambda event: event.text == "Monitored by PDL. PT Asleep")
    slow_sleep = first_event(events, lambda event: event.text.lower().startswith("slow sleep"))
    windows = []
    if onset:
        windows.append(("technician_sleep_onset_clip", onset.start_s, onset.end_s))
    if asleep:
        windows.append(("first_30m_after_asleep_marker", asleep.start_s, asleep.start_s + 1800.0))
    if slow_sleep:
        windows.append(("technician_slow_sleep_clip", slow_sleep.start_s, slow_sleep.end_s))
    return windows


def detections_in_window(detections: list[Detection], start_s: float, end_s: float) -> list[Detection]:
    return [detection for detection in detections if start_s <= detection.t < end_s]


def extract_average(raw, detections: list[Detection], *, before_s: float, after_s: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    sfreq = float(raw.info["sfreq"])
    before = int(before_s * sfreq)
    after = int(after_s * sfreq)
    times = (np.arange(-before, after) / sfreq) * 1000.0
    data = {channel: get_channel_data(raw, channel) for channel in CHANNELS}
    aligned = {channel: [] for channel in CHANNELS}
    for detection in detections:
        center = int(round(detection.t * sfreq))
        start = center - before
        stop = center + after
        if start < 0 or stop > raw.n_times:
            continue
        sign = np.sign(data[detection.peak_channel][center]) or 1.0
        for channel in CHANNELS:
            aligned[channel].append(sign * data[channel][start:stop])
    averages = {}
    for channel, rows in aligned.items():
        averages[channel] = np.mean(rows, axis=0) if rows else np.full(times.shape, np.nan)
    return times, averages


def write_summary(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_window(path: Path, title: str, times: np.ndarray, right_avg: dict[str, np.ndarray], left_avg: dict[str, np.ndarray]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    groups = [
        ("Posterior right detections", RIGHT + LEFT),
        ("Frontal and eye leads, right detections", FRONTAL + EYES),
        ("Posterior left mirror detections", LEFT + RIGHT),
    ]
    colors = {
        "O2": "#c0392b", "T6": "#d35400", "P4": "#8e44ad",
        "O1": "#2c6fbb", "T5": "#2471a3", "P3": "#16a085",
        "Fp1": "#555555", "Fp2": "#777777", "F3": "#999999", "F4": "#bbbbbb",
        "E1/Pg1": "#4d4d4d", "E2/Pg2": "#6d6d6d",
    }
    for ax, (label, channels) in zip(axes, groups):
        source = left_avg if label.startswith("Posterior left") else right_avg
        for channel in channels:
            ax.plot(times, source[channel], label=channel, lw=1.3, color=colors.get(channel))
        ax.axvline(0, color="#222222", lw=0.8, ls=":")
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("uV")
        ax.legend(ncol=6, fontsize=7, frameon=False)
    axes[-1].set_xlabel("ms from detector peak")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def group_peak(avg: dict[str, np.ndarray], group: tuple[str, ...]) -> float:
    peaks = [float(np.nanmax(np.abs(avg[channel]))) for channel in group if not np.all(np.isnan(avg[channel]))]
    return max(peaks) if peaks else float("nan")


def peak_metrics(avg: dict[str, np.ndarray]) -> dict[str, float]:
    right_peak = group_peak(avg, RIGHT)
    left_peak = group_peak(avg, LEFT)
    frontal_peak = group_peak(avg, FRONTAL)
    eye_peak = group_peak(avg, EYES)
    total = right_peak + left_peak
    return {
        "right_peak_uv": right_peak,
        "left_peak_uv": left_peak,
        "frontal_peak_uv": frontal_peak,
        "eye_peak_uv": eye_peak,
        "right_left_ratio": right_peak / left_peak if left_peak else np.inf,
        "lateralization_index": (right_peak - left_peak) / total if total else np.nan,
        "frontal_right_ratio": frontal_peak / right_peak if right_peak else np.inf,
        "eye_right_ratio": eye_peak / right_peak if right_peak else np.inf,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create peak-aligned waveform audit figures.")
    parser.add_argument("--edf", type=Path, default=DEFAULT_EDF)
    parser.add_argument("--events", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT / "waveforms")
    parser.add_argument("--k", type=float, default=3.0)
    parser.add_argument("--lateral-ratio", type=float, default=1.3)
    parser.add_argument("--frontal-ratio", type=float, default=0.9)
    parser.add_argument("--before", type=float, default=0.25)
    parser.add_argument("--after", type=float, default=0.45)
    args = parser.parse_args()

    events_path = args.events or (Path(__file__).resolve().parent / "demo_data" / "demo_events.sqlite")
    events = read_events(events_path)

    print("Loading waveform channels ...")
    raw = load_waveform_raw(args.edf)
    print("Running detector ...")
    right = detect_side(raw, "right", k=args.k, lateral_ratio=args.lateral_ratio, frontal_ratio=args.frontal_ratio)
    left = detect_side(raw, "left", k=args.k, lateral_ratio=args.lateral_ratio, frontal_ratio=args.frontal_ratio)

    rows = []
    for name, start_s, end_s in window_definitions(events):
        right_events = detections_in_window(right.detections, start_s, end_s)
        left_events = detections_in_window(left.detections, start_s, end_s)
        times, right_avg = extract_average(raw, right_events, before_s=args.before, after_s=args.after)
        _, left_avg = extract_average(raw, left_events, before_s=args.before, after_s=args.after)
        plot_window(
            args.out / f"{name}_waveforms.png",
            f"{name}: right n={len(right_events)}, left n={len(left_events)}",
            times,
            right_avg,
            left_avg,
        )
        right_metrics = peak_metrics(right_avg)
        left_metrics = peak_metrics(left_avg)
        rows.append(
            {
                "window": name,
                "start_s": f"{start_s:.3f}",
                "end_s": f"{end_s:.3f}",
                "right_detections": len(right_events),
                "left_mirror_detections": len(left_events),
                "right_event_avg_right_left_ratio": f"{right_metrics['right_left_ratio']:.3f}",
                "right_event_avg_li": f"{right_metrics['lateralization_index']:.3f}",
                "right_event_avg_frontal_right_ratio": f"{right_metrics['frontal_right_ratio']:.3f}",
                "right_event_avg_eye_right_ratio": f"{right_metrics['eye_right_ratio']:.3f}",
                "left_event_avg_right_left_ratio": f"{left_metrics['right_left_ratio']:.3f}",
                "left_event_avg_li": f"{left_metrics['lateralization_index']:.3f}",
                "left_event_avg_frontal_right_ratio": f"{left_metrics['frontal_right_ratio']:.3f}",
                "left_event_avg_eye_right_ratio": f"{left_metrics['eye_right_ratio']:.3f}",
            }
        )
    write_summary(args.out / "waveform_summary.csv", rows)
    print(f"wrote {args.out / 'waveform_summary.csv'}")


if __name__ == "__main__":
    main()

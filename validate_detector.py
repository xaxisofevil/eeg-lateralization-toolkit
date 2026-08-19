#!/usr/bin/env python
"""Validate detector output against technician annotations.

This script audits alignment between Cadwell event annotations and the
referential detector in detector.py. It is for validation only. It does not
make clinical severity claims.
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from detector import Candidate, Detection, detect_side, load_detector_raw, nearest_detection


ROOT = Path(__file__).resolve().parent
DEFAULT_EDF = ROOT / "demo_data" / "demo_recording.edf"
DEFAULT_EVENTS = ROOT / "demo_data" / "demo_events.sqlite"
DEFAULT_REPORT = ROOT / "demo_data" / "report" / "validation"

EXACT_RIGHT_TEXT = "right occipital parietal sw"
RELATED_RE = re.compile(
    r"right occipital|rt\. occipital|occipital parietal|right occipital post",
    re.I,
)


@dataclass(frozen=True)
class Event:
    event_type: str
    text: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass(frozen=True)
class Match:
    hit: bool
    rule: str
    nearest: Detection | None
    delta_s: float | None
    in_window: bool


def read_events(path: Path) -> list[Event]:
    con = sqlite3.connect(path)
    cur = con.cursor()
    rows = cur.execute(
        """
        select EventType, Text, StartOffset, EndOffset
        from Events
        where coalesce(Deleted, 0) = 0
        order by StartOffset
        """
    ).fetchall()
    con.close()
    out = []
    for event_type, text, start_offset, end_offset in rows:
        if start_offset is None:
            continue
        start_s = start_offset * 1e-7
        end_s = (end_offset if end_offset is not None else start_offset) * 1e-7
        out.append(Event(event_type, (text or "").strip(), start_s, end_s))
    return out


def exact_right_marks(events: list[Event]) -> list[Event]:
    return [event for event in events if event.text.lower().strip() == EXACT_RIGHT_TEXT]


def related_right_marks(events: list[Event]) -> list[Event]:
    return [event for event in events if RELATED_RE.search(event.text)]


def sleep_related_events(events: list[Event]) -> list[Event]:
    sleep_re = re.compile(r"sleep|awake|eyes closed|7hz|stage|n2|n3|arousal", re.I)
    return [event for event in events if sleep_re.search(event.text)]


def match_event(
    detections: list[Detection],
    event: Event,
    *,
    clip_pad_s: float,
    point_pad_s: float,
) -> Match:
    nearest = nearest_detection(detections, event.start_s)
    delta = None if nearest is None else nearest.t - event.start_s
    if event.duration_s > 0:
        lo = event.start_s - clip_pad_s
        hi = event.end_s + clip_pad_s
        in_window = any(lo <= detection.t <= hi for detection in detections)
        return Match(in_window, f"interval +/- {clip_pad_s:g}s", nearest, delta, in_window)

    in_window = any(abs(detection.t - event.start_s) <= point_pad_s for detection in detections)
    return Match(in_window, f"point +/- {point_pad_s:g}s", nearest, delta, in_window)


def count_in_window(detections: list[Detection], start_s: float, end_s: float) -> int:
    return sum(1 for detection in detections if start_s <= detection.t < end_s)


def lateralization_metrics(right_count: int, left_count: int) -> dict[str, float]:
    ratio = right_count / left_count if left_count else np.inf
    total = right_count + left_count
    li = (right_count - left_count) / total if total else np.nan
    return {"rl_ratio": ratio, "li": li}


def event_hit_from_times(
    times: np.ndarray,
    event: Event,
    *,
    clip_pad_s: float,
    point_pad_s: float,
) -> bool:
    if event.duration_s > 0:
        return bool(np.any((times >= event.start_s - clip_pad_s) & (times <= event.end_s + clip_pad_s)))
    return bool(np.any(np.abs(times - event.start_s) <= point_pad_s))


def match_count_from_times(
    times: np.ndarray,
    events: list[Event],
    *,
    clip_pad_s: float,
    point_pad_s: float,
) -> int:
    return sum(
        event_hit_from_times(times, event, clip_pad_s=clip_pad_s, point_pad_s=point_pad_s)
        for event in events
    )


def null_match_summary(
    detections: list[Detection],
    events: list[Event],
    *,
    duration_s: float,
    clip_pad_s: float,
    point_pad_s: float,
    iterations: int,
    seed: int,
) -> dict[str, float]:
    observed_times = np.array([detection.t for detection in detections], dtype=float)
    observed = match_count_from_times(
        observed_times,
        events,
        clip_pad_s=clip_pad_s,
        point_pad_s=point_pad_s,
    )
    rng = np.random.default_rng(seed)
    counts = np.zeros(iterations, dtype=float)
    for i in range(iterations):
        random_times = np.sort(rng.uniform(0.0, duration_s, size=observed_times.size))
        counts[i] = match_count_from_times(
            random_times,
            events,
            clip_pad_s=clip_pad_s,
            point_pad_s=point_pad_s,
        )
    return {
        "observed": float(observed),
        "null_mean": float(np.mean(counts)),
        "null_p05": float(np.percentile(counts, 5)),
        "null_p50": float(np.percentile(counts, 50)),
        "null_p95": float(np.percentile(counts, 95)),
        "null_min": float(np.min(counts)),
        "null_max": float(np.max(counts)),
    }


def write_null_audit(
    path: Path,
    rows: list[tuple[str, list[Event]]],
    detections: list[Detection],
    *,
    duration_s: float,
    clip_pad_s: float,
    point_pad_s: float,
    iterations: int,
    seed: int,
) -> list[dict[str, str]]:
    out = []
    for label, events in rows:
        summary = null_match_summary(
            detections,
            events,
            duration_s=duration_s,
            clip_pad_s=clip_pad_s,
            point_pad_s=point_pad_s,
            iterations=iterations,
            seed=seed,
        )
        out.append(
            {
                "label_set": label,
                "events": len(events),
                "detections": len(detections),
                "iterations": iterations,
                "seed": seed,
                "observed_hits": f"{summary['observed']:.0f}",
                "null_mean_hits": f"{summary['null_mean']:.2f}",
                "null_p05_hits": f"{summary['null_p05']:.0f}",
                "null_p50_hits": f"{summary['null_p50']:.0f}",
                "null_p95_hits": f"{summary['null_p95']:.0f}",
                "null_min_hits": f"{summary['null_min']:.0f}",
                "null_max_hits": f"{summary['null_max']:.0f}",
            }
        )
    write_csv(path, out)
    return out


def write_mark_audit(
    path: Path,
    label: str,
    events: list[Event],
    right: list[Detection],
    *,
    clip_pad_s: float,
    point_pad_s: float,
) -> tuple[int, int]:
    rows = []
    hits = 0
    for idx, event in enumerate(events, 1):
        match = match_event(right, event, clip_pad_s=clip_pad_s, point_pad_s=point_pad_s)
        if match.hit:
            hits += 1
        nearest = match.nearest
        rows.append(
            {
                "label_set": label,
                "index": idx,
                "event_type": event.event_type,
                "text": event.text,
                "start_s": f"{event.start_s:.3f}",
                "end_s": f"{event.end_s:.3f}",
                "duration_s": f"{event.duration_s:.3f}",
                "match_rule": match.rule,
                "hit": int(match.hit),
                "nearest_detection_s": "" if nearest is None else f"{nearest.t:.3f}",
                "nearest_delta_s": "" if match.delta_s is None else f"{match.delta_s:.3f}",
                "nearest_peak_channel": "" if nearest is None else nearest.peak_channel,
                "nearest_primary_uv": "" if nearest is None else f"{nearest.primary_uv:.3f}",
                "nearest_contra_uv": "" if nearest is None else f"{nearest.contra_uv:.3f}",
                "nearest_frontal_uv": "" if nearest is None else f"{nearest.frontal_uv:.3f}",
                "nearest_lateral_ratio": "" if nearest is None else f"{nearest.lateral_ratio:.3f}",
                "nearest_frontal_ratio": "" if nearest is None else f"{nearest.frontal_ratio:.3f}",
            }
        )
    write_csv(path, rows)
    return hits, len(events)


def sleep_onset_windows(events: list[Event]) -> list[tuple[str, float, float]]:
    eyes_closed = first_event(events, lambda event: event.text.lower() == "eyes closed")
    sleep_onset = first_event(events, lambda event: "sleep onset" in event.text.lower())
    asleep = first_event(events, lambda event: event.text == "Monitored by PDL. PT Asleep")
    slow_sleep = first_event(events, lambda event: event.text.lower().startswith("slow sleep"))

    windows = []
    if eyes_closed and sleep_onset:
        windows.append(("eyes_closed_to_sleep_onset_clip", eyes_closed.start_s, sleep_onset.start_s))
    if sleep_onset:
        windows.append(("technician_sleep_onset_clip", sleep_onset.start_s, sleep_onset.end_s))
    if sleep_onset and asleep:
        windows.append(("after_sleep_onset_clip_to_asleep_marker", sleep_onset.end_s, asleep.start_s))
    if asleep:
        windows.append(("first_30m_after_asleep_marker", asleep.start_s, asleep.start_s + 1800.0))
    if slow_sleep:
        windows.append(("technician_slow_sleep_clip", slow_sleep.start_s, slow_sleep.end_s))
    return [(name, start, end) for name, start, end in windows if end > start]


def baseline_windows(
    events: list[Event],
    *,
    duration_s: float,
    sleep_start_s: float,
    seed: int,
) -> list[tuple[str, float, float]]:
    rng = np.random.default_rng(seed)
    windows = []
    awake_stop = max(0.0, sleep_start_s - 600.0)
    sleep_start = sleep_start_s + 1800.0
    sleep_stop = max(sleep_start, events[-1].start_s - duration_s)
    for label, lo, hi in (
        ("random_awake_baseline", 600.0, awake_stop - duration_s),
        ("random_established_sleep_baseline", sleep_start, sleep_stop),
    ):
        if hi <= lo:
            continue
        start = float(rng.uniform(lo, hi))
        windows.append((label, start, start + duration_s))
    return windows


def first_event(events: list[Event], predicate) -> Event | None:
    for event in events:
        if predicate(event):
            return event
    return None


def write_sleep_window_audit(
    path: Path,
    events: list[Event],
    right: list[Detection],
    left: list[Detection],
) -> list[dict[str, str]]:
    rows = []
    asleep = first_event(events, lambda event: event.text == "Monitored by PDL. PT Asleep")
    onset = first_event(events, lambda event: "sleep onset" in event.text.lower())
    windows = sleep_onset_windows(events)
    if asleep and onset:
        windows.extend(
            baseline_windows(
                events,
                duration_s=onset.duration_s,
                sleep_start_s=asleep.start_s,
                seed=20260716,
            )
        )
    for name, start_s, end_s in windows:
        dur_min = (end_s - start_s) / 60.0
        right_count = count_in_window(right, start_s, end_s)
        left_count = count_in_window(left, start_s, end_s)
        lat = lateralization_metrics(right_count, left_count)
        rows.append(
            {
                "window": name,
                "start_s": f"{start_s:.3f}",
                "end_s": f"{end_s:.3f}",
                "duration_min": f"{dur_min:.3f}",
                "right_detections": right_count,
                "left_mirror_detections": left_count,
                "right_per_min": f"{right_count / dur_min:.3f}" if dur_min else "",
                "left_per_min": f"{left_count / dur_min:.3f}" if dur_min else "",
                "right_minus_left_per_min": f"{(right_count - left_count) / dur_min:.3f}" if dur_min else "",
                "right_left_ratio": f"{lat['rl_ratio']:.3f}",
                "lateralization_index": f"{lat['li']:.3f}",
            }
        )
    write_csv(path, rows)
    return rows


def write_candidate_audit(
    path: Path,
    label: str,
    events: list[Event],
    candidates: list[Candidate],
    *,
    clip_pad_s: float,
    point_pad_s: float,
) -> None:
    rows = []
    for idx, event in enumerate(events, 1):
        if event.duration_s > 0:
            start = event.start_s - clip_pad_s
            end = event.end_s + clip_pad_s
            rule = f"interval +/- {clip_pad_s:g}s"
        else:
            start = event.start_s - point_pad_s
            end = event.start_s + point_pad_s
            rule = f"point +/- {point_pad_s:g}s"
        nearby = [candidate for candidate in candidates if start <= candidate.t <= end]
        if not nearby:
            rows.append(
                {
                    "label_set": label,
                    "index": idx,
                    "event_type": event.event_type,
                    "text": event.text,
                    "event_start_s": f"{event.start_s:.3f}",
                    "event_end_s": f"{event.end_s:.3f}",
                    "event_duration_s": f"{event.duration_s:.3f}",
                    "candidate_window_rule": rule,
                    "candidate_t_s": "",
                    "candidate_delta_s": "",
                    "peak_channel": "",
                    "primary_uv": "",
                    "contra_uv": "",
                    "frontal_uv": "",
                    "lateral_ratio": "",
                    "frontal_ratio": "",
                    "envelope_uv": "",
                    "veto_reason": "no_candidate",
                }
            )
            continue
        for candidate in nearby:
            rows.append(
                {
                    "label_set": label,
                    "index": idx,
                    "event_type": event.event_type,
                    "text": event.text,
                    "event_start_s": f"{event.start_s:.3f}",
                    "event_end_s": f"{event.end_s:.3f}",
                    "event_duration_s": f"{event.duration_s:.3f}",
                    "candidate_window_rule": rule,
                    "candidate_t_s": f"{candidate.t:.3f}",
                    "candidate_delta_s": f"{candidate.t - event.start_s:.3f}",
                    "peak_channel": candidate.peak_channel,
                    "primary_uv": f"{candidate.primary_uv:.3f}",
                    "contra_uv": f"{candidate.contra_uv:.3f}",
                    "frontal_uv": f"{candidate.frontal_uv:.3f}",
                    "lateral_ratio": f"{candidate.lateral_ratio:.3f}",
                    "frontal_ratio": f"{candidate.frontal_ratio:.3f}",
                    "envelope_uv": f"{candidate.envelope_uv:.3f}",
                    "veto_reason": candidate.veto_reason,
                }
            )
    write_csv(path, rows)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate detector against technician annotations.")
    parser.add_argument("--edf", type=Path, default=DEFAULT_EDF)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--k", type=float, default=3.0)
    parser.add_argument("--lateral-ratio", type=float, default=1.3)
    parser.add_argument("--frontal-ratio", type=float, default=0.9)
    parser.add_argument("--clip-pad", type=float, default=5.0)
    parser.add_argument("--point-pad", type=float, default=30.0)
    parser.add_argument("--null-iterations", type=int, default=200)
    parser.add_argument("--null-seed", type=int, default=20260716)
    args = parser.parse_args()

    events = read_events(args.events)
    exact = exact_right_marks(events)
    related = related_right_marks(events)

    print("Loading detector channels ...")
    raw = load_detector_raw(args.edf)
    print(f"Loaded {len(raw.ch_names)} channels, {raw.n_times / raw.info['sfreq'] / 3600:.2f} h")

    print("Running right detector ...")
    right_run = detect_side(
        raw,
        "right",
        k=args.k,
        lateral_ratio=args.lateral_ratio,
        frontal_ratio=args.frontal_ratio,
    )
    print("Running left mirror detector ...")
    left_run = detect_side(
        raw,
        "left",
        k=args.k,
        lateral_ratio=args.lateral_ratio,
        frontal_ratio=args.frontal_ratio,
    )

    exact_hits, exact_total = write_mark_audit(
        args.report / "exact_right_mark_audit.csv",
        "exact_right_occipital_parietal_sw",
        exact,
        right_run.detections,
        clip_pad_s=args.clip_pad,
        point_pad_s=args.point_pad,
    )
    related_hits, related_total = write_mark_audit(
        args.report / "related_right_mark_audit.csv",
        "related_right_posterior_annotations",
        related,
        right_run.detections,
        clip_pad_s=args.clip_pad,
        point_pad_s=args.point_pad,
    )
    sleep_rows = write_sleep_window_audit(
        args.report / "sleep_onset_window_audit.csv",
        events,
        right_run.detections,
        left_run.detections,
    )
    null_rows = write_null_audit(
        args.report / "mark_match_null_audit.csv",
        [
            ("exact_right_occipital_parietal_sw", exact),
            ("related_right_posterior_annotations", related),
        ],
        right_run.detections,
        duration_s=raw.n_times / raw.info["sfreq"],
        clip_pad_s=args.clip_pad,
        point_pad_s=args.point_pad,
        iterations=args.null_iterations,
        seed=args.null_seed,
    )
    write_candidate_audit(
        args.report / "exact_right_candidate_audit.csv",
        "exact_right_occipital_parietal_sw",
        exact,
        right_run.candidates,
        clip_pad_s=args.clip_pad,
        point_pad_s=args.point_pad,
    )
    write_csv(
        args.report / "sleep_related_annotations.csv",
        [
            {
                "event_type": event.event_type,
                "text": event.text,
                "start_s": f"{event.start_s:.3f}",
                "end_s": f"{event.end_s:.3f}",
                "duration_s": f"{event.duration_s:.3f}",
            }
            for event in sleep_related_events(events)
        ],
    )

    duration_min = raw.n_times / raw.info["sfreq"] / 60.0
    print()
    print("Detector validation summary")
    print(f"settings: K={args.k:g}, lateral_ratio={args.lateral_ratio:g}, frontal_ratio={args.frontal_ratio:g}")
    print(f"right detections: {len(right_run.detections)} ({len(right_run.detections) / duration_min:.2f}/min)")
    print(f"left mirror detections: {len(left_run.detections)} ({len(left_run.detections) / duration_min:.2f}/min)")
    print(
        "right candidates: "
        f"{right_run.candidate_count}, lateral veto {right_run.lateral_veto_count}, "
        f"frontal veto {right_run.frontal_veto_count}"
    )
    print(f"exact right marks: {exact_hits}/{exact_total} matched")
    print(f"related right/posterior annotations: {related_hits}/{related_total} matched")
    print(f"match rule: clips use interval +/- {args.clip_pad:g}s, point marks use +/- {args.point_pad:g}s")
    for row in null_rows:
        print(
            f"null {row['label_set']}: observed {row['observed_hits']}/{row['events']}, "
            f"null p50 {row['null_p50_hits']}, p95 {row['null_p95_hits']}"
        )
    print()
    print("Sleep-onset audit windows")
    for row in sleep_rows:
        print(
            f"{row['window']}: right {row['right_detections']}, "
            f"left {row['left_mirror_detections']}, "
            f"R-L/min {row['right_minus_left_per_min']}"
        )
    print()
    print(f"wrote {args.report / 'exact_right_mark_audit.csv'}")
    print(f"wrote {args.report / 'exact_right_candidate_audit.csv'}")
    print(f"wrote {args.report / 'related_right_mark_audit.csv'}")
    print(f"wrote {args.report / 'mark_match_null_audit.csv'}")
    print(f"wrote {args.report / 'sleep_onset_window_audit.csv'}")
    print(f"wrote {args.report / 'sleep_related_annotations.csv'}")


if __name__ == "__main__":
    main()

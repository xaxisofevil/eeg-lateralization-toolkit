#!/usr/bin/env python
"""Referential right-posterior sharp-transient detector.

This module holds the detector under validation. It detects broad-field
posterior transients on Cz-referenced channels, then applies contralateral and
frontal vetoes. It does not compute clinical severity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


RIGHT_POSTERIOR = ("O2", "T6", "P4")
LEFT_POSTERIOR = ("O1", "T5", "P3")
FRONTAL = ("Fp1", "Fp2", "F3", "F4")


@dataclass(frozen=True)
class Detection:
    t: float
    side: str
    peak_channel: str
    primary_uv: float
    contra_uv: float
    frontal_uv: float
    lateral_ratio: float
    frontal_ratio: float
    envelope_uv: float


@dataclass(frozen=True)
class Candidate:
    t: float
    side: str
    peak_channel: str
    primary_uv: float
    contra_uv: float
    frontal_uv: float
    lateral_ratio: float
    frontal_ratio: float
    envelope_uv: float
    veto_reason: str


@dataclass(frozen=True)
class DetectorRun:
    detections: list[Detection]
    candidates: list[Candidate]
    candidate_count: int
    lateral_veto_count: int
    frontal_veto_count: int
    threshold_uv: float
    median_uv: float
    robust_sigma_uv: float


def channel_base(label: str) -> str:
    """Return the 10-20 base label from a Cadwell/MNE channel name."""
    return label.replace("EEG ", "").split("-")[0].strip()


def load_detector_raw(path: Path):
    """Load only the channels needed for detector validation."""
    import mne

    needed = {
        "EEG O2-Cz", "EEG T6-Cz", "EEG P4-Cz",
        "EEG O1-Cz", "EEG T5-Cz", "EEG P3-Cz",
        "EEG Fp1-Cz", "EEG Fp2-Cz", "EEG F3-Cz", "EEG F4-Cz",
    }
    mne.set_log_level("ERROR")
    return mne.io.read_raw_edf(path, include=sorted(needed), preload=True, verbose="ERROR")


def get_channel_data(raw, base: str) -> np.ndarray:
    """Return a Cz-referenced channel by 10-20 base name, in microvolts."""
    for label in raw.ch_names:
        if channel_base(label) == base:
            return raw.get_data(picks=[label])[0] * 1e6
    raise KeyError(f"Channel not found: {base}")


def detect_side(
    raw,
    side: str,
    *,
    k: float = 3.0,
    lateral_ratio: float = 1.3,
    frontal_ratio: float = 0.9,
    band: tuple[float, float] = (4.0, 40.0),
    min_sep_s: float = 0.2,
    window_s: float = 0.04,
) -> DetectorRun:
    """Detect lateralized posterior transients on one referential side."""
    from scipy.signal import butter, find_peaks, sosfiltfilt

    if side not in {"right", "left"}:
        raise ValueError("side must be 'right' or 'left'")

    primary_names = RIGHT_POSTERIOR if side == "right" else LEFT_POSTERIOR
    contra_names = LEFT_POSTERIOR if side == "right" else RIGHT_POSTERIOR
    primary = {name: get_channel_data(raw, name) for name in primary_names}
    contra = {name: get_channel_data(raw, name) for name in contra_names}
    frontal = {name: get_channel_data(raw, name) for name in FRONTAL}

    sfreq = float(raw.info["sfreq"])
    nyq = sfreq / 2.0
    lo, hi = band
    if hi >= nyq:
        hi = nyq - 1.0
    sos = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
    primary_filtered = {name: sosfiltfilt(sos, values) for name, values in primary.items()}
    contra_filtered = {name: sosfiltfilt(sos, values) for name, values in contra.items()}
    frontal_filtered = {name: sosfiltfilt(sos, values) for name, values in frontal.items()}
    envelope = sum(np.abs(values) for values in primary_filtered.values())

    median = float(np.median(envelope))
    sigma = float(1.4826 * np.median(np.abs(envelope - median)) + 1e-9)
    threshold = median + k * sigma
    peaks, props = find_peaks(
        envelope,
        height=threshold,
        distance=int(min_sep_s * sfreq),
    )

    half_window = int(window_s * sfreq)
    lateral_veto = 0
    frontal_veto = 0
    kept: list[Detection] = []
    candidates: list[Candidate] = []

    for peak in peaks:
        start = max(0, peak - half_window)
        stop = min(raw.n_times, peak + half_window)
        p_chan, p_uv = max(
            (
                (name, float(np.max(np.abs(values[start:stop]))))
                for name, values in primary_filtered.items()
            ),
            key=lambda item: item[1],
        )
        contra_uv = max(
            float(np.max(np.abs(values[start:stop]))) for values in contra_filtered.values()
        ) + 1e-9
        frontal_uv = max(
            float(np.max(np.abs(values[start:stop]))) for values in frontal_filtered.values()
        )
        lat_ratio = p_uv / contra_uv if contra_uv else np.inf
        f_ratio = frontal_uv / p_uv if p_uv else np.inf
        veto_reason = "kept"
        if p_uv < lateral_ratio * contra_uv:
            lateral_veto += 1
            veto_reason = "lateral"
            candidates.append(
                Candidate(
                    t=float(peak / sfreq),
                    side=side,
                    peak_channel=p_chan,
                    primary_uv=float(p_uv),
                    contra_uv=float(contra_uv),
                    frontal_uv=float(frontal_uv),
                    lateral_ratio=float(lat_ratio),
                    frontal_ratio=float(f_ratio),
                    envelope_uv=float(envelope[peak]),
                    veto_reason=veto_reason,
                )
            )
            continue

        if f_ratio > frontal_ratio:
            frontal_veto += 1
            veto_reason = "frontal"
            candidates.append(
                Candidate(
                    t=float(peak / sfreq),
                    side=side,
                    peak_channel=p_chan,
                    primary_uv=float(p_uv),
                    contra_uv=float(contra_uv),
                    frontal_uv=float(frontal_uv),
                    lateral_ratio=float(lat_ratio),
                    frontal_ratio=float(f_ratio),
                    envelope_uv=float(envelope[peak]),
                    veto_reason=veto_reason,
                )
            )
            continue

        candidates.append(
            Candidate(
                t=float(peak / sfreq),
                side=side,
                peak_channel=p_chan,
                primary_uv=float(p_uv),
                contra_uv=float(contra_uv),
                frontal_uv=float(frontal_uv),
                lateral_ratio=float(lat_ratio),
                frontal_ratio=float(f_ratio),
                envelope_uv=float(envelope[peak]),
                veto_reason=veto_reason,
            )
        )
        kept.append(
            Detection(
                t=float(peak / sfreq),
                side=side,
                peak_channel=p_chan,
                primary_uv=float(p_uv),
                contra_uv=float(contra_uv),
                frontal_uv=float(frontal_uv),
                lateral_ratio=float(lat_ratio),
                frontal_ratio=float(f_ratio),
                envelope_uv=float(envelope[peak]),
            )
        )

    deduped: list[Detection] = []
    last = -9.0
    for detection in sorted(kept, key=lambda item: item.t):
        if detection.t - last >= min_sep_s:
            deduped.append(detection)
            last = detection.t

    return DetectorRun(
        detections=deduped,
        candidates=candidates,
        candidate_count=int(len(peaks)),
        lateral_veto_count=int(lateral_veto),
        frontal_veto_count=int(frontal_veto),
        threshold_uv=float(threshold),
        median_uv=median,
        robust_sigma_uv=sigma,
    )


def nearest_detection(detections: list[Detection], t: float) -> Detection | None:
    if not detections:
        return None
    return min(detections, key=lambda detection: abs(detection.t - t))

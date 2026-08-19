#!/usr/bin/env python
"""Generate a synthetic recording and annotation database for demoing the
detector/validation pipeline without any real patient data.

Writes:
  demo_data/demo_recording.edf   Cz-referenced synthetic EEG, ~3.75h
  demo_data/demo_events.sqlite   annotation DB matching the schema the
    validation scripts expect (Events table: EventType, Text, StartOffset,
    EndOffset, Deleted), mirroring the shape of a vendor EEG-system export

The synthetic recording plants right-posterior sharp transients that are
strongly lateralized while "awake" and de-lateralize (more bilateral, lower
rate) once "asleep", to illustrate the kind of state-dependent lateralization
pattern this toolkit was built to characterize and validate. All signal and
annotation content here is synthetic. Nothing in this file or its output is
real patient data.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import mne

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "demo_data"

SFREQ = 100.0
AWAKE_S = 6000.0     # 0 - 100 min: awake (long enough for 1h baseline sampling)
ONSET_S = 300.0      # sleep-onset transition
SLEEP_S = 12000.0    # established sleep (long enough for 3h post-anchor windows)
TOTAL_S = AWAKE_S + ONSET_S + SLEEP_S
ONSET_START = AWAKE_S
ONSET_END = AWAKE_S + ONSET_S
SLEEP_START = ONSET_END

RIGHT = ("O2", "T6", "P4")
LEFT = ("O1", "T5", "P3")
FRONTAL = ("Fp1", "Fp2", "F3", "F4")
EYES = ("E1/Pg1", "E2/Pg2")
CHANNELS = RIGHT + LEFT + FRONTAL + EYES

RNG = np.random.default_rng(2026)


def pink_background(n: int, uv: float) -> np.ndarray:
    x = RNG.standard_normal(n)
    x = np.convolve(x, np.ones(6) / 6, mode="same")
    return uv * 1e-6 * x


def posterior_alpha(t: np.ndarray, awake_mask: np.ndarray, uv: float) -> np.ndarray:
    return uv * 1e-6 * np.sin(2 * np.pi * 9.0 * t) * awake_mask


def plant_transients(sig: np.ndarray, times_s: list[float], amp_uv: float, width_s: float = 0.09) -> None:
    for center in times_s:
        i0 = int((center - 3 * width_s) * SFREQ)
        i1 = int((center + 3 * width_s) * SFREQ)
        if i0 < 0 or i1 >= len(sig):
            continue
        local_t = (np.arange(i0, i1) / SFREQ) - center
        envelope = np.exp(-(local_t ** 2) / (2 * width_s ** 2))
        burst = amp_uv * 1e-6 * envelope * np.sin(2 * np.pi * 18.0 * local_t)
        after_wave = 0.4 * amp_uv * 1e-6 * envelope * np.sin(2 * np.pi * 3.5 * local_t)
        sig[i0:i1] += burst + after_wave


def poisson_times(rate_per_min: float, lo_s: float, hi_s: float) -> list[float]:
    if rate_per_min <= 0 or hi_s <= lo_s:
        return []
    n_expected = rate_per_min * (hi_s - lo_s) / 60.0
    n = RNG.poisson(n_expected)
    return sorted(RNG.uniform(lo_s, hi_s, size=n).tolist())


def build_recording():
    n = int(SFREQ * TOTAL_S)
    t = np.arange(n) / SFREQ
    awake_mask = (t < AWAKE_S).astype(float)

    data = {name: pink_background(n, uv=8.0) for name in CHANNELS}
    for name in RIGHT + LEFT:
        data[name] += posterior_alpha(t, awake_mask, uv=10.0)

    # Right-posterior focus: frequent + strongly lateralized while awake,
    # a brief elevated burst at sleep onset, sparse + more bilateral once
    # established sleep sets in (mirrors POSTS washing out lateralization).
    awake_marks = poisson_times(6.0, 60.0, AWAKE_S - 60.0)
    onset_marks = poisson_times(14.0, ONSET_START, ONSET_END)
    sleep_right = poisson_times(2.0, SLEEP_START, TOTAL_S)
    sleep_bilateral = poisson_times(1.6, SLEEP_START, TOTAL_S)

    for name in RIGHT:
        plant_transients(data[name], awake_marks, amp_uv=95.0)
        plant_transients(data[name], onset_marks, amp_uv=90.0)
        plant_transients(data[name], sleep_right, amp_uv=80.0)
        plant_transients(data[name], sleep_bilateral, amp_uv=55.0)

    for name in LEFT:
        faint_awake = poisson_times(0.6, 60.0, ONSET_END - 10.0)
        plant_transients(data[name], faint_awake, amp_uv=35.0)
        plant_transients(data[name], sleep_bilateral, amp_uv=50.0)

    blink_times = poisson_times(3.0, 30.0, AWAKE_S)
    for name in ("Fp1", "Fp2") + EYES:
        plant_transients(data[name], blink_times, amp_uv=70.0, width_s=0.15)

    array = np.stack([data[name] for name in CHANNELS], axis=0)
    ch_names = [f"{name}-Cz" if name in EYES else f"EEG {name}-Cz" for name in CHANNELS]
    info = mne.create_info(ch_names, SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(array, info, verbose="ERROR")

    marks = {
        "exact_right": awake_marks[:8] + onset_marks[:2],
        "onset_window": (ONSET_START, ONSET_END),
        "asleep_marker": SLEEP_START,
        "slow_sleep_window": (SLEEP_START + 300.0, SLEEP_START + 600.0),
    }
    return raw, marks


def write_events_db(path: Path, marks: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.execute(
        """
        create table Events (
            EventID integer primary key,
            EventType text,
            Text text,
            StartOffset integer,
            EndOffset integer,
            Deleted integer default 0
        )
        """
    )

    def offset(seconds: float) -> int:
        return int(round(seconds * 1e7))

    rows = []
    for ts in marks["exact_right"]:
        end = ts + float(RNG.uniform(1.5, 9.0))
        rows.append(("UserClipEvent", "right occipital parietal sw", offset(ts), offset(end)))

    onset_start, onset_end = marks["onset_window"]
    rows.append(("Comment", "Eyes Closed", offset(onset_start - 2.0), offset(onset_start - 2.0)))
    rows.append(("Comment", "7hz", offset(onset_start - 1.5), offset(onset_start - 1.5)))
    rows.append(("UserClipEvent", "sleep onset with increased rt. occipital parietal sw", offset(onset_start), offset(onset_end)))
    rows.append(("Comment", "Monitored by PDL. PT Asleep", offset(marks["asleep_marker"]), offset(marks["asleep_marker"])))
    slow_start, slow_end = marks["slow_sleep_window"]
    rows.append(("UserClipEvent", "slow sleep", offset(slow_start), offset(slow_end)))

    con.executemany(
        "insert into Events (EventType, Text, StartOffset, EndOffset) values (?, ?, ?, ?)",
        rows,
    )
    con.commit()
    con.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Building synthetic recording ...")
    raw, marks = build_recording()
    edf_path = OUT_DIR / "demo_recording.edf"
    raw.export(str(edf_path), fmt="edf", overwrite=True, verbose="ERROR")
    print(f"wrote {edf_path}")

    events_path = OUT_DIR / "demo_events.sqlite"
    write_events_db(events_path, marks)
    print(f"wrote {events_path}")


if __name__ == "__main__":
    main()

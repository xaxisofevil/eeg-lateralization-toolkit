#!/usr/bin/env python
"""
eeg_review.py - objective right-vs-left occipital screening for an overnight EEG.

Purpose: help confirm that the RIGHT occipital region (O2) shows an abnormality
while the other regions do not. It does this quantitatively so the finding is a
number and a picture, not a judgment call:

  1. Spectral asymmetry (for focal SLOWING): band power at O2 vs O1, plus every
     other left/right pair, so an isolated right-occipital excess of slow
     activity stands out against symmetric everywhere else.
  2. Transient flagging (for SPIKES / sharp discharges): a nonlinear-energy pass
     on posterior bipolar chains, counting candidate events per chain and
     listing the loudest ones with timestamps to jump to.
  3. A scalp topomap and per-region bar chart so a right-occipital focus lights
     up spatially.
  4. An optional interactive double-banana scroll window (MNE) for eyeballing
     flagged times.

This is a screening aid, not a diagnosis. Read the tracing (EDFbrowser or the
--view window) and defer to the neurologist. The point is to make the specific
right-occipital claim easy to check.

Usage:
    python eeg_review.py path/to/recording.edf
    python eeg_review.py rec.edf --view            # also open the scroll window
    python eeg_review.py rec.edf --line-freq 60    # US mains; use 50 in EU
    python eeg_review.py rec.edf --report out_dir  # where PNG/HTML land

If the file is a vendor format MNE cannot read, the script says so and points at
conversion. EDF/EDF+ is read directly.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# numpy 2.x renamed trapz -> trapezoid; support both.
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

# ----------------------------------------------------------------------------
# 10-20 vocabulary and regions
# ----------------------------------------------------------------------------

# Canonical 10-20 names MNE's standard montage understands. Old nomenclature
# (T3/T4/T5/T6) maps to the modern equivalents.
OLD_TO_NEW = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}

# Left/right pairs used for the asymmetry table. Occipital is first on purpose.
LR_PAIRS = [
    ("O1", "O2"),   # occipital  <- the pair we care about most
    ("P7", "P8"),   # posterior temporal (occipital-adjacent)
    ("P3", "P4"),   # parietal
    ("T7", "T8"),   # mid temporal
    ("C3", "C4"),   # central
    ("F7", "F8"),   # inferior frontal
    ("F3", "F4"),   # frontal
    ("Fp1", "Fp2"), # frontopolar
]

# Regional groupings for the bar chart.
REGIONS = {
    "Occipital L": ["O1"],
    "Occipital R": ["O2"],
    "P-Temporal L": ["P7"],
    "P-Temporal R": ["P8"],
    "Parietal L": ["P3"],
    "Parietal R": ["P4"],
    "Temporal L": ["T7"],
    "Temporal R": ["T8"],
    "Central L": ["C3"],
    "Central R": ["C4"],
    "Frontal L": ["Fp1", "F3", "F7"],
    "Frontal R": ["Fp2", "F4", "F8"],
}

# Posterior bipolar chains for the transient pass (right listed first so the
# order matches how we read the asymmetry).
POSTERIOR_CHAINS = [
    ("P4", "O2"),  # right parieto-occipital
    ("P8", "O2"),  # right temporo-occipital
    ("P3", "O1"),  # left parieto-occipital
    ("P7", "O1"),  # left temporo-occipital
]

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
SLOW_BANDS = ("delta", "theta")  # focal slowing lives here


# ----------------------------------------------------------------------------
# Channel-name normalization
# ----------------------------------------------------------------------------

def canonical_name(raw_label: str) -> str | None:
    """Reduce a messy EDF channel label to a canonical 10-20 name, or None.

    Handles the common decorations: 'EEG O2-REF', 'POL O2', 'O2-A1', 'EEG O2'.
    """
    s = raw_label.strip()
    for prefix in ("EEG ", "POL ", "EEG", "POL"):
        if s.upper().startswith(prefix.upper()):
            s = s[len(prefix):].strip()
            break
    # Drop a reference suffix: 'O2-A1', 'O2-REF', 'O2-LE', 'O2/A2'.
    for sep in ("-", "/"):
        if sep in s:
            s = s.split(sep)[0].strip()
    if not s:
        return None
    # Normalize case to 10-20 convention: first letters upper, trailing digit,
    # 'z' lowercase (Fz, Cz, Pz, Oz).
    low = s.lower()
    table = {
        "fp1": "Fp1", "fp2": "Fp2", "fpz": "Fpz",
        "f7": "F7", "f3": "F3", "fz": "Fz", "f4": "F4", "f8": "F8",
        "t7": "T7", "t3": "T7", "c3": "C3", "cz": "Cz", "c4": "C4",
        "t8": "T8", "t4": "T8",
        "p7": "P7", "t5": "P7", "p3": "P3", "pz": "Pz", "p4": "P4",
        "p8": "P8", "t6": "P8",
        "o1": "O1", "oz": "Oz", "o2": "O2",
        "a1": "A1", "a2": "A2", "m1": "A1", "m2": "A2",
    }
    return table.get(low)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_raw(path: Path, line_freq: float, lfreq: float, hfreq: float):
    """Read the file, rename channels to 10-20, set montage, filter.

    Returns (raw, mapping) where mapping is original->canonical for the channels
    we kept. Exits with a helpful message if MNE cannot read the format.
    """
    import mne

    mne.set_log_level("WARNING")
    suffix = path.suffix.lower()
    try:
        if suffix in (".edf", ".bdf"):
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR") \
                if suffix == ".edf" else \
                mne.io.read_raw_bdf(path, preload=True, verbose="ERROR")
        elif suffix in (".fif", ".fif.gz"):
            raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
        elif suffix in (".set",):
            raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
        elif suffix in (".vhdr",):
            raw = mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")
        elif suffix in (".cnt",):
            raw = mne.io.read_raw_cnt(path, preload=True, verbose="ERROR")
        else:
            _unreadable(path)
    except Exception as exc:  # noqa: BLE001 - want a friendly message for any read failure
        print(f"\nCould not read {path.name}: {exc}", file=sys.stderr)
        _unreadable(path)

    # Map channels to canonical 10-20 names; keep only recognized EEG channels.
    mapping = {}
    keep = []
    for ch in raw.ch_names:
        canon = canonical_name(ch)
        if canon is not None and canon not in mapping.values():
            mapping[ch] = canon
            keep.append(ch)
    if not any(v in ("O1", "O2") for v in mapping.values()):
        print("\nDid not find O1/O2 channels after name cleanup. Channels present:",
              file=sys.stderr)
        print("  " + ", ".join(raw.ch_names), file=sys.stderr)
        print("Edit canonical_name() to match this device's labels.", file=sys.stderr)
        sys.exit(2)

    raw.pick(keep)
    raw.rename_channels(mapping)
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    try:
        raw.set_montage("standard_1020", match_case=False, on_missing="ignore")
    except Exception:
        pass

    # Filter: notch out mains, band-pass to the clinical range.
    if line_freq:
        nyq = raw.info["sfreq"] / 2.0
        freqs = [f for f in np.arange(line_freq, nyq, line_freq)]
        if freqs:
            raw.notch_filter(freqs, verbose="ERROR")
    raw.filter(lfreq, min(hfreq, raw.info["sfreq"] / 2.0 - 1.0), verbose="ERROR")
    return raw, mapping


def _unreadable(path: Path):
    print(
        "\nThis format is not directly readable. If it is a vendor recording\n"
        "(Nihon Kohden .eeg/.pnt, Natus/XLTEK .erd, Persyst .lay, Micromed .trc),\n"
        "export it to EDF+ from the acquisition software, or use EDFbrowser's\n"
        "converters, then re-run this script on the .edf.\n"
        f"File given: {path}",
        file=sys.stderr,
    )
    sys.exit(2)


# ----------------------------------------------------------------------------
# Artifact rejection + shared epoch analysis
# ----------------------------------------------------------------------------
#
# Raw overnight EEG is full of movement and electrode-pop artifact, worst in the
# occipital channels the patient lies on. Averaging the whole night lets that
# artifact dominate and produces meaningless, contradictory asymmetries. So every
# measure below is computed on the SAME set of artifact-free epochs: reject once,
# reuse everywhere. Verdict, severity, and the timeline can no longer disagree
# because they read the same clean epochs.

PTP_MAX_UV = 400.0    # epoch peak-to-peak over this on any live channel = artifact
JUMP_MAX_UV = 80.0    # single-sample jump over this = electrode pop / movement
AI_THRESHOLD = 0.15   # per-epoch slow asymmetry counted as "abnormal"


@dataclass
class PairResult:
    left: str
    right: str
    present: bool
    slow_ai: float          # asymmetry index of slow-band power, (R-L)/(R+L)
    band_ai: dict           # per-band asymmetry index


@dataclass
class Persistence:
    left: str
    right: str
    present: bool
    epoch_ai: np.ndarray    # slow-band AI per epoch (NaN on artifact epochs)
    times: np.ndarray       # epoch start times (s)
    median_ai: float        # median AI over clean epochs
    active_ai: float        # median AI over above-threshold epochs on the busy side
    active_side: str        # "right" or "left": which side the excess is on
    pct_above: float        # % of CLEAN epochs with |AI| above threshold
    delta_frac: float       # of the excess slow power, fraction that is delta


@dataclass
class EpochData:
    times: np.ndarray       # epoch start times (s)
    bad: np.ndarray         # bool mask, True = artifact epoch
    bp: dict                # band -> (n_epochs, n_channels) average-ref band power
    ch_index: dict
    epoch_s: float
    pct_bad: float
    psd: np.ndarray         # (n_channels, n_freqs) mean PSD over clean epochs
    freqs: np.ndarray


def analyze_epochs(raw, epoch_s=30.0, ptp_max=PTP_MAX_UV, jump_max=JUMP_MAX_UV):
    """Average-reference, split into epochs, flag artifact, compute band powers.

    An epoch is bad if ANY live channel has peak-to-peak > ptp_max or a
    single-sample jump > jump_max (microvolts). A channel that is flat over the
    whole recording (e.g. a self-referenced Cz) is excluded from the test so its
    zero trace does not mask real artifact.
    """
    from scipy.signal import welch

    ref = raw.copy().set_eeg_reference("average", verbose="ERROR")
    sfreq = ref.info["sfreq"]
    step = int(epoch_s * sfreq)
    data = ref.get_data()  # volts, (n_ch, n_times)
    ch_index = {c: i for i, c in enumerate(ref.ch_names)}
    n_ch = len(ch_index)
    n_epochs = max(1, data.shape[1] // step)
    if data.shape[1] < step:
        step = data.shape[1]
    times = np.arange(n_epochs) * epoch_s

    live = data.std(axis=1) > 1e-9          # channels carrying signal
    nperseg = min(step, int(sfreq * 4))
    bp = {b: np.zeros((n_epochs, n_ch)) for b in BANDS}
    bad = np.zeros(n_epochs, dtype=bool)
    psd_sum = None
    freqs = None
    clean_count = 0

    for e in range(n_epochs):
        seg = data[:, e * step:(e + 1) * step]
        seg_uv = seg * 1e6
        live_seg = seg_uv[live]
        ptp = live_seg.max(axis=1) - live_seg.min(axis=1)
        jump = (np.abs(np.diff(live_seg, axis=1)).max(axis=1)
                if live_seg.shape[1] > 1 else np.zeros(live_seg.shape[0]))
        if (ptp > ptp_max).any() or (jump > jump_max).any():
            bad[e] = True
        f, p = welch(seg, fs=sfreq, nperseg=nperseg, axis=1)  # p: (n_ch, n_freqs)
        for b, (lo, hi) in BANDS.items():
            sel = (f >= lo) & (f < hi)
            bp[b][e] = _trapz(p[:, sel], f[sel], axis=1) if sel.any() else 0.0
        if not bad[e]:
            psd_sum = p.copy() if psd_sum is None else psd_sum + p
            freqs = f
            clean_count += 1

    if psd_sum is None:  # everything flagged; fall back so plots still render
        psd_sum = p; freqs = f; clean_count = 1
    mean_psd = psd_sum / clean_count
    pct_bad = 100.0 * bad.mean()
    return EpochData(times, bad, bp, ch_index, epoch_s, pct_bad, mean_psd, freqs)


def clean_powers(ed: EpochData) -> dict:
    """Per-channel slow/other band power averaged over CLEAN epochs only."""
    clean = ~ed.bad
    use = clean if clean.any() else np.ones_like(clean)
    return {b: ed.bp[b][use].mean(axis=0) for b in BANDS}


def pairs_from_epochs(ed: EpochData):
    """Grand-average left/right pair asymmetries over clean epochs."""
    powers = clean_powers(ed)
    results = []
    for left, right in LR_PAIRS:
        present = left in ed.ch_index and right in ed.ch_index
        band_ai = {}
        if present:
            li, ri = ed.ch_index[left], ed.ch_index[right]
            for b in BANDS:
                L, R = powers[b][li], powers[b][ri]
                band_ai[b] = (R - L) / (R + L) if (R + L) > 0 else np.nan
            Ls = sum(powers[b][li] for b in SLOW_BANDS)
            Rs = sum(powers[b][ri] for b in SLOW_BANDS)
            slow_ai = (Rs - Ls) / (Rs + Ls) if (Rs + Ls) > 0 else np.nan
        else:
            band_ai = {b: np.nan for b in BANDS}
            slow_ai = np.nan
        results.append(PairResult(left, right, present, slow_ai, band_ai))
    return results


def persistence_from_epochs(ed: EpochData):
    """Per-epoch slow AI per pair, artifact epochs blanked to NaN."""
    clean = ~ed.bad
    results = []
    for left, right in LR_PAIRS:
        present = left in ed.ch_index and right in ed.ch_index
        if not present:
            results.append(Persistence(left, right, False, np.array([]), ed.times,
                                       np.nan, np.nan, "n/a", np.nan, np.nan))
            continue
        li, ri = ed.ch_index[left], ed.ch_index[right]
        Ls = sum(ed.bp[b][:, li] for b in SLOW_BANDS)
        Rs = sum(ed.bp[b][:, ri] for b in SLOW_BANDS)
        denom = Ls + Rs
        with np.errstate(invalid="ignore", divide="ignore"):
            ais = np.where(denom > 0, (Rs - Ls) / denom, np.nan)
        ais[ed.bad] = np.nan  # do not let artifact epochs into the timeline
        valid = ais[~np.isnan(ais)]
        median_ai = float(np.median(valid)) if valid.size else np.nan
        pct = float(100.0 * np.mean(np.abs(valid) > AI_THRESHOLD)) if valid.size else np.nan
        flagged = valid[np.abs(valid) > AI_THRESHOLD]
        if flagged.size:
            side = "right" if np.median(flagged) > 0 else "left"
            same = flagged[flagged > 0] if side == "right" else flagged[flagged < 0]
            active_ai = float(np.median(same)) if same.size else float(np.median(flagged))
        else:
            side, active_ai = "n/a", np.nan
        cm = clean & (denom > 0)
        dexcess = float(np.maximum(ed.bp["delta"][cm, ri] - ed.bp["delta"][cm, li], 0).sum())
        sexcess = float(np.maximum(Rs[cm] - Ls[cm], 0).sum())
        delta_frac = dexcess / sexcess if sexcess > 0 else np.nan
        results.append(Persistence(left, right, True, ais, ed.times,
                                   median_ai, active_ai, side, pct, delta_frac))
    return results


def severity_grade(occ_pers: Persistence | None) -> str:
    """Descriptive, within-subject severity for the occipital pair. Not a
    clinical grade: magnitude x persistence x band composition."""
    if occ_pers is None or not occ_pers.present or np.isnan(occ_pers.median_ai):
        return "Severity: occipital pair unavailable."
    p = occ_pers.pct_above
    # If essentially nothing crosses threshold, call it what it is and stop.
    if np.isnan(p) or p < 5 or np.isnan(occ_pers.active_ai):
        return (f"Severity (within-subject): no sustained occipital asymmetry "
                f"(only {0 if np.isnan(p) else p:.0f}% of epochs above threshold).")
    # Magnitude is judged WHEN PRESENT, not averaged over the whole night.
    mag = abs(occ_pers.active_ai)
    side = occ_pers.active_side
    if mag < 0.20:
        magw = "mild"
    elif mag < 0.35:
        magw = "moderate"
    else:
        magw = "marked"
    if p < 15:
        persw = "brief/intermittent"
    elif p < 50:
        persw = "intermittent"
    elif p < 85:
        persw = "frequent"
    else:
        persw = "near-continuous"
    band = ""
    if not np.isnan(occ_pers.delta_frac):
        band = (" delta-dominant" if occ_pers.delta_frac > 0.5 else " theta-dominant")
    return (f"Severity (within-subject): {magw} {side} occipital slowing when present, "
            f"{persw} across the night ({p:.0f}% of epochs; AI ~{occ_pers.active_ai:+.2f} "
            f"when active),{band}.")


# ----------------------------------------------------------------------------
# Transient flagging (spikes)
# ----------------------------------------------------------------------------

@dataclass
class ChainResult:
    anode: str
    cathode: str
    present: bool
    n_events: int
    rate_per_min: float
    top_times: list       # list of (t_seconds, peak_uv), loudest first


def teager(x: np.ndarray) -> np.ndarray:
    """Teager-Kaiser nonlinear energy: emphasizes sharp, high-frequency events."""
    e = np.empty_like(x)
    e[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    e[0] = e[-1] = 0.0
    return e


def flag_transients(raw, ed: EpochData, min_sep_s=0.2, amp_lo=25.0, amp_hi=300.0):
    """Candidate sharp transients on each posterior bipolar chain, artifact-gated.

    An event only counts if it falls in a clean (non-artifact) epoch AND its peak
    bipolar amplitude is in the epileptiform-plausible band amp_lo..amp_hi (uV).
    That band is the whole point: real spikes are tens to a couple hundred uV and
    sharp; the movement and electrode-pop artifact that swamped the first version
    is hundreds to thousands of uV and gets rejected on amplitude alone. Still a
    screening pointer to timestamps, not a spike call.
    """
    hp = raw.copy().filter(5.0, None, verbose="ERROR")
    sfreq = hp.info["sfreq"]
    data = hp.get_data() * 1e6  # microvolts
    ch_index = {c: i for i, c in enumerate(hp.ch_names)}
    step = int(ed.epoch_s * sfreq)
    clean_min = float((~ed.bad).sum() * ed.epoch_s / 60.0) or (hp.n_times / sfreq / 60.0)
    min_sep = int(min_sep_s * sfreq)
    half = int(0.05 * sfreq)  # +/- 50 ms window around a peak

    def epoch_bad(sample):
        e = int(sample // step)
        return e < ed.bad.size and ed.bad[e]

    results = []
    for anode, cathode in POSTERIOR_CHAINS:
        present = anode in ch_index and cathode in ch_index
        if not present:
            results.append(ChainResult(anode, cathode, False, 0, 0.0, []))
            continue
        bip = data[ch_index[anode]] - data[ch_index[cathode]]
        energy = teager(bip)
        med = np.median(energy)
        mad = np.median(np.abs(energy - med)) + 1e-30
        z = (energy - med) / (1.4826 * mad)
        above = np.where(z > 8.0)[0]

        events = []
        last = -min_sep * 2
        for idx in above:
            if idx - last < min_sep:
                continue
            lo, hi = max(0, idx - half), min(len(bip), idx + half)
            peak = float(np.max(np.abs(bip[lo:hi])))
            if peak < amp_lo or peak > amp_hi:   # reject flat noise AND gross artifact
                continue
            if epoch_bad(idx):                    # reject anything in a bad epoch
                continue
            events.append((idx / sfreq, peak))
            last = idx

        events.sort(key=lambda t: t[1], reverse=True)
        results.append(ChainResult(
            anode, cathode, True, len(events),
            len(events) / clean_min if clean_min > 0 else 0.0,
            events[:10],
        ))
    return results


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def verdict(pairs) -> str:
    """One-line read of whether the pattern matches 'right occipital only'."""
    occ = next((p for p in pairs if (p.left, p.right) == ("O1", "O2")), None)
    if occ is None or not occ.present:
        return "Occipital pair O1/O2 not available; cannot assess."
    others = [p for p in pairs if p.present and (p.left, p.right) != ("O1", "O2")]
    other_max = max((abs(p.slow_ai) for p in others if not np.isnan(p.slow_ai)),
                    default=0.0)
    occ_ai = occ.slow_ai
    side = "RIGHT" if occ_ai > 0 else "LEFT"
    strong = abs(occ_ai) > 0.15  # ~15% slow-power asymmetry
    isolated = abs(occ_ai) > other_max + 0.08
    if strong and isolated and occ_ai > 0:
        return (f"Consistent with an isolated RIGHT occipital slowing "
                f"(O2 slow-power asymmetry {occ_ai:+.2f}; next-largest elsewhere "
                f"{other_max:.2f}).")
    if strong and occ_ai > 0:
        return (f"Right occipital slow-power asymmetry present ({occ_ai:+.2f}) "
                f"but other regions also asymmetric (up to {other_max:.2f}); "
                f"not cleanly isolated to the occiput.")
    if strong:
        return (f"Occipital slow-power favors the {side} side ({occ_ai:+.2f}), not "
                f"the right. This measures slowing only; a right-sided SPIKE finding "
                f"would not appear here - check the transient times and read the tracing.")
    return (f"No strong occipital slow-power asymmetry ({occ_ai:+.2f}). Slowing is not "
            f"the story here; if the finding is epileptiform, see the transient times "
            f"and read the tracing at those points.")


def build_report(path, raw, pairs, chains, persistence, powers, ch_index,
                 psd, freqs, pct_bad, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    occ_pers = next((p for p in persistence if (p.left, p.right) == ("O1", "O2")), None)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 13.5), facecolor="white")
    gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 0.8, 1.1],
                          hspace=0.45, wspace=0.25)

    accent_r = "#c0392b"   # right
    accent_l = "#2c6fbb"   # left

    # (1) O1 vs O2 PSD overlay.
    ax = fig.add_subplot(gs[0, 0])
    for ch, color, label in ((("O1"), accent_l, "O1 (left)"),
                             (("O2"), accent_r, "O2 (right)")):
        if ch in ch_index:
            ax.semilogy(freqs, psd[ch_index[ch]], color=color, lw=1.6, label=label)
    for lo, hi in (BANDS["delta"], BANDS["theta"]):
        ax.axvspan(lo, hi, color="#000", alpha=0.04)
    ax.set_title("Occipital spectra: O2 vs O1", fontsize=11, weight="bold")
    ax.set_xlabel("Hz"); ax.set_ylabel("power")
    ax.set_xlim(1, 30); ax.legend(fontsize=8, frameon=False)

    # (2) Per-region slow-band power bars.
    ax = fig.add_subplot(gs[0, 1])
    labels, vals, colors = [], [], []
    for name, chs in REGIONS.items():
        present = [c for c in chs if c in ch_index]
        if not present:
            continue
        slow = np.mean([sum(powers[b][ch_index[c]] for b in SLOW_BANDS) for c in present])
        labels.append(name); vals.append(slow)
        colors.append(accent_r if name.endswith("R") else accent_l)
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_title("Slow-band power (delta+theta) by region", fontsize=11, weight="bold")
    ax.set_xlabel("power")

    # (3) Asymmetry index per pair (occipital highlighted).
    ax = fig.add_subplot(gs[1, 0])
    present_pairs = [p for p in pairs if p.present]
    names = [f"{p.right}/{p.left}" for p in present_pairs]
    ais = [p.slow_ai for p in present_pairs]
    bar_colors = ["#c0392b" if (p.left, p.right) == ("O1", "O2") else "#9aa0a6"
                  for p in present_pairs]
    yy = np.arange(len(names))
    ax.barh(yy, ais, color=bar_colors)
    ax.axvline(0, color="#333", lw=0.8)
    ax.axvline(0.15, color="#c0392b", lw=0.7, ls="--")
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("slow-power asymmetry  (R-L)/(R+L)")
    ax.set_title("Right-minus-left asymmetry (dashed = 0.15)", fontsize=11, weight="bold")

    # (4) Topomap of slow-band power.
    ax = fig.add_subplot(gs[1, 1])
    _topomap(ax, raw, powers, ch_index)
    ax.set_title("Slow-band power topography", fontsize=11, weight="bold")

    # (5) Persistence timeline: occipital slow-AI across the whole night.
    ax = fig.add_subplot(gs[2, :])
    if occ_pers is not None and occ_pers.present and occ_pers.epoch_ai.size:
        hrs = occ_pers.times / 3600.0
        ai = occ_pers.epoch_ai
        finite = np.isfinite(ai)
        ax.plot(hrs, ai, color="#555", lw=0.7)
        ax.fill_between(hrs, 0, ai, where=(finite & (ai > 0)), color=accent_r,
                        alpha=0.35, interpolate=True)
        ax.fill_between(hrs, 0, ai, where=(finite & (ai <= 0)), color=accent_l,
                        alpha=0.35, interpolate=True)
        ax.axhline(0, color="#333", lw=0.7)
        ax.axhline(AI_THRESHOLD, color="#c0392b", lw=0.7, ls="--")
        ax.axhline(-AI_THRESHOLD, color="#2c6fbb", lw=0.7, ls="--")
        ax.set_xlim(hrs[0], hrs[-1] if hrs[-1] > 0 else 1)
        ax.set_ylim(-1, 1)
        ax.set_xlabel("hours into recording")
        ax.set_ylabel("O2/O1 slow AI")
        ax.set_title("Occipital slow-power asymmetry over the night "
                     "(gaps = artifact epochs removed; red above dashed = right)",
                     fontsize=11, weight="bold")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "persistence timeline unavailable", ha="center",
                va="center", transform=ax.transAxes)

    # (6) Transient counts on posterior chains.
    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")
    lines = [f"Data quality: {100.0 - pct_bad:.0f}% of the night clean "
             f"({pct_bad:.0f}% rejected as artifact). All numbers below use clean epochs only.",
             "",
             "Posterior bipolar chains - candidate sharp transients "
             "(25-300 uV, artifact-gated; screening pointer, not spike calls):", ""]
    for c in chains:
        if not c.present:
            lines.append(f"  {c.anode}-{c.cathode}:  channels missing")
            continue
        tops = ", ".join(f"{_hms(t)} ({uv:.0f}uV)" for t, uv in c.top_times[:5])
        lines.append(f"  {c.anode}-{c.cathode}:  {c.n_events} events "
                     f"({c.rate_per_min:.2f}/min)   loudest: {tops or 'none'}")
    lines += ["", severity_grade(occ_pers), "", "VERDICT: " + verdict(pairs)]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left",
            family="DejaVu Sans Mono", fontsize=9, transform=ax.transAxes)

    fig.suptitle(f"Occipital screening - {path.name}", fontsize=13, weight="bold", y=0.995)
    png = out_dir / (path.stem + "_occipital_report.png")
    fig.savefig(png, dpi=130, bbox_inches="tight")

    # Self-contained HTML wrapping the PNG plus the text summary.
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    plt.close(fig)
    html = out_dir / (path.stem + "_occipital_report.html")
    html.write_text(_html(path, pairs, chains, occ_pers, b64), encoding="utf-8")
    return png, html


def _topomap(ax, raw, powers, ch_index):
    import mne
    slow = np.array([sum(powers[b][i] for b in SLOW_BANDS) for i in range(len(raw.ch_names))])
    try:
        mne.viz.plot_topomap(slow, raw.info, axes=ax, show=False, cmap="Reds",
                             contours=4, sensors=True)
    except Exception as exc:  # montage/position issues should not kill the report
        ax.axis("off")
        ax.text(0.5, 0.5, f"topomap unavailable\n({exc})", ha="center", va="center",
                fontsize=8, transform=ax.transAxes)


def _html(path, pairs, chains, occ_pers, b64):
    rows = "".join(
        f"<tr><td>{p.right}/{p.left}</td><td class='n'>{p.slow_ai:+.3f}</td>"
        f"<td class='n'>{p.band_ai['delta']:+.2f}</td><td class='n'>{p.band_ai['theta']:+.2f}</td>"
        f"<td class='n'>{p.band_ai['alpha']:+.2f}</td></tr>"
        for p in pairs if p.present
    )
    chain_rows = "".join(
        f"<tr><td>{c.anode}-{c.cathode}</td><td class='n'>{c.n_events}</td>"
        f"<td class='n'>{c.rate_per_min:.1f}</td>"
        f"<td>{', '.join(_hms(t) for t, _ in c.top_times[:5]) or 'none'}</td></tr>"
        for c in chains if c.present
    )
    return f"""<!doctype html><meta charset=utf-8>
<title>Occipital screening - {path.name}</title>
<style>
 body{{font:15px/1.5 system-ui,Segoe UI,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}}
 h1{{font-size:1.3rem}} .v{{background:#fdf0ee;border-left:4px solid #c0392b;padding:.8rem 1rem;margin:1rem 0}}
 table{{border-collapse:collapse;width:100%;margin:1rem 0}} th,td{{padding:.4rem .6rem;border-bottom:1px solid #e3e3e3;text-align:left}}
 td.n{{font-variant-numeric:tabular-nums;text-align:right}} img{{max-width:100%;height:auto}}
 caption{{text-align:left;font-weight:600;margin:.4rem 0}}
</style>
<h1>Occipital screening - {path.name}</h1>
<div class=v><b>Verdict:</b> {verdict(pairs)}<br><b>{severity_grade(occ_pers)}</b></div>
<img src="data:image/png;base64,{b64}" alt="report figure">
<table><caption>Slow-power asymmetry (R-L)/(R+L), by pair</caption>
<tr><th>pair (R/L)</th><th>slow</th><th>delta</th><th>theta</th><th>alpha</th></tr>{rows}</table>
<table><caption>Posterior chains - candidate transients</caption>
<tr><th>chain</th><th>events</th><th>/min</th><th>loudest times</th></tr>{chain_rows}</table>
<p style="color:#666;font-size:.85rem">Screening aid only. Positive asymmetry favors the RIGHT side.
Read the tracing in EDFbrowser or the --view window and defer to the neurologist.</p>
"""


def _hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


# ----------------------------------------------------------------------------
# Interactive scroll (double banana, posterior chains emphasized)
# ----------------------------------------------------------------------------

def open_viewer(raw):
    import mne
    banana = [
        ("Fp1", "F7"), ("F7", "T7"), ("T7", "P7"), ("P7", "O1"),
        ("Fp2", "F8"), ("F8", "T8"), ("T8", "P8"), ("P8", "O2"),
        ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
        ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
    ]
    present = set(raw.ch_names)
    anodes, cathodes = [], []
    for a, c in banana:
        if a in present and c in present:
            anodes.append(a); cathodes.append(c)
    try:
        bip = mne.set_bipolar_reference(raw.copy(), anodes, cathodes, verbose="ERROR")
        picks = [f"{a}-{c}" for a, c in zip(anodes, cathodes)]
        bip.plot(picks=picks, duration=15, scalings=dict(eeg=75e-6),
                 title="Double banana - posterior chains at bottom", block=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Interactive view failed ({exc}); showing standard montage instead.",
              file=sys.stderr)
        raw.plot(duration=15, block=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Right-vs-left occipital EEG screening.")
    ap.add_argument("file", type=Path, help="EEG recording (EDF/EDF+ preferred)")
    ap.add_argument("--line-freq", type=float, default=60.0,
                    help="mains frequency to notch out (US 60, EU 50; 0 to skip)")
    ap.add_argument("--lfreq", type=float, default=1.0, help="high-pass Hz")
    ap.add_argument("--hfreq", type=float, default=40.0, help="low-pass Hz")
    ap.add_argument("--report", type=Path, default=None,
                    help="output dir for PNG/HTML (default: alongside the file)")
    ap.add_argument("--view", action="store_true", help="open interactive scroll window")
    ap.add_argument("--epoch", type=float, default=30.0, help="epoch length seconds")
    ap.add_argument("--ptp-max", type=float, default=PTP_MAX_UV,
                    help="reject epoch if any channel peak-to-peak exceeds this (uV)")
    ap.add_argument("--jump-max", type=float, default=JUMP_MAX_UV,
                    help="reject epoch on any single-sample jump above this (uV)")
    args = ap.parse_args()

    if not args.file.exists():
        print(f"No such file: {args.file}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {args.file.name} ...")
    raw, mapping = load_raw(args.file, args.line_freq, args.lfreq, args.hfreq)
    dur = raw.n_times / raw.info["sfreq"]
    print(f"  {len(raw.ch_names)} EEG channels, {dur/3600:.1f} h at "
          f"{raw.info['sfreq']:.0f} Hz")
    print(f"  channels: {', '.join(raw.ch_names)}")

    print("Epoching and rejecting artifact ...")
    ed = analyze_epochs(raw, epoch_s=args.epoch, ptp_max=args.ptp_max,
                        jump_max=args.jump_max)
    kept = 100.0 - ed.pct_bad
    print(f"  {ed.times.size} epochs of {args.epoch:.0f}s; "
          f"{ed.pct_bad:.0f}% rejected as artifact, {kept:.0f}% clean")
    if kept < 10:
        print("  WARNING: almost everything was rejected; results are unreliable. "
              "Loosen --ptp-max/--jump-max or check the recording.")
    print("Computing asymmetry and persistence on clean epochs ...")
    pairs = pairs_from_epochs(ed)
    persistence = persistence_from_epochs(ed)
    powers = clean_powers(ed)
    print("Flagging transients (artifact-gated) ...")
    chains = flag_transients(raw, ed)

    out_dir = args.report or args.file.parent
    png, html = build_report(args.file, raw, pairs, chains, persistence, powers,
                             ed.ch_index, ed.psd, ed.freqs, ed.pct_bad, out_dir)

    occ_pers = next((p for p in persistence if (p.left, p.right) == ("O1", "O2")), None)
    print(f"\nData quality: {kept:.0f}% of the night usable after artifact rejection.")
    print(severity_grade(occ_pers))
    print(verdict(pairs))
    print(f"\nReport: {html}\n        {png}")

    if args.view:
        print("Opening interactive viewer (close the window to exit) ...")
        open_viewer(raw)


if __name__ == "__main__":
    main()

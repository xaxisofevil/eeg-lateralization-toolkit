"""Generate a synthetic overnight EDF with a planted RIGHT occipital slowing.

Every channel gets pink-ish background plus posterior alpha. O2 additionally
gets a burst of delta/theta over the middle third of the recording, so the
script should report a right-occipital, near-continuous-ish, delta-dominant
finding while every other pair stays symmetric.
"""
import numpy as np
import mne

sfreq = 200.0
dur_min = 20            # short stand-in for a night; long enough to epoch
n = int(sfreq * 60 * dur_min)
t = np.arange(n) / sfreq
rng = np.random.default_rng(0)

chs = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4",
       "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2", "Oz"]

def background():
    x = rng.standard_normal(n)
    # crude 1/f tilt via cumulative smoothing
    x = np.convolve(x, np.ones(8) / 8, mode="same")
    return 8e-6 * x

data = np.zeros((len(chs), n))
for i, c in enumerate(chs):
    sig = background()
    if c in ("O1", "O2", "Oz", "P7", "P8"):
        sig += 12e-6 * np.sin(2 * np.pi * 10 * t)   # posterior alpha, symmetric
    data[i] = sig

# Plant right-occipital slowing over the middle third: strong delta + theta on O2.
o2 = chs.index("O2")
seg = (t > dur_min * 60 / 3) & (t < 2 * dur_min * 60 / 3)
data[o2][seg] += 30e-6 * np.sin(2 * np.pi * 2.5 * t[seg])   # delta
data[o2][seg] += 18e-6 * np.sin(2 * np.pi * 6.0 * t[seg])   # theta

info = mne.create_info(chs, sfreq, ch_types="eeg")
raw = mne.io.RawArray(data, info, verbose="ERROR")
raw.export("synthetic_right_occipital.edf", fmt="edf", overwrite=True, verbose="ERROR")
print("wrote synthetic_right_occipital.edf")

# Methodology and validation history

This documents how the detector reached its current state, in order, because
the failures and how they were caught are the actual content here. A detector
that looks right and a detector that has been proven right are different
things, and most of this project is the gap between them.

## Bug 1: bipolar cancellation

The first detector ran on bipolar chains (e.g. P4-O2, T6-O2), which is the
standard clinical montage for reading a tracing by eye. It missed most of the
annotated events it was built to find (11-21% recall against a set of marked
exemplars).

The discharges turned out to be broad-field: they show up at similar
amplitude across adjacent posterior channels when referenced to a common
reference (here, Cz). A bipolar montage subtracts adjacent channels, so a
broad-field discharge that is nearly equal at P4 and O2 cancels to a few
microvolts in the P4-O2 derivation, exactly the range indistinguishable from
noise. The montage that's best for a human reading a tracing by eye was
actively hiding the signal from an automated detector.

**Fix:** detect on referential channels directly (O2, T6, P4 vs Cz), not
bipolar derivations.

## Bug 2: an artifact gate that ate the pathology

An early version filtered out any second with high-frequency/EMG content
before detecting, on the theory that high-frequency energy usually means
muscle or movement artifact. It also broke recall, because sharp discharges
*have* real high-frequency content by construction; a discharge sharp enough
to be clinically interesting is sharp enough to trip an HF gate built to
reject noise. Removing that gate took recall from roughly 68% to 95-100%
against the same mark set.

The general lesson: an artifact filter tuned against a description of
"artifact" that overlaps with the signal of interest will remove the signal.
Every rejection rule in this codebase is checked against what it does to
known-positive examples, not just what it does to known-noise ones.

## Bug 3: asymmetric amplitude measurement biased the vetoes

After fixing the montage, two detections that should have matched annotated
marks still failed the contralateral veto. The cause: the veto compared the
primary channel's amplitude at a single sample against the contralateral and
frontal channels' *windowed maximum* over ±40ms. Comparing a point sample
against a windowed max is not a fair comparison; it systematically inflates
the "competing" channels and makes the veto more likely to fire regardless of
what's actually happening at the peak.

**Fix:** measure primary, contralateral, and frontal amplitude the same way
(windowed max, on the same filtered signal) so the veto is symmetric.

## Discovering the validation metric itself was broken

With the montage and veto issues fixed, the detector matched essentially
every annotated mark (20/20 exact, 24/24 related in the source case). That
looked like a validated detector. It wasn't: at the resulting firing rate,
matching happens by chance. A rate-matched null model settles this concretely,
`mark_match_null_audit.csv` runs the same matching procedure against randomly
placed timestamps at the observed detection rate. If random timestamps score
as well as the real detector, mark-matching proves nothing about the
detector's quality, only about its firing rate. That's exactly what happened
here: null p50 was 20/20 and 24/24, identical to the observed score.

This is the load-bearing methodological point of the whole project: a
validation metric has to be checked against a null before it's trusted, or it
will validate anything that fires often enough.

## Replacing raw counts with scale-free lateralization

Detector firing rate is not a portable quantity: the threshold is a
per-recording adaptive statistic (median + K x MAD of that recording's own
envelope), so a rate measured one way isn't comparable to a rate measured a
different way, across recordings, or even across parameter settings within
the same recording. A parameter sweep across six threshold levels showed
raw right-minus-left counts swinging by more than 10x while the right/left
*ratio* and the lateralization index `LI = (R-L)/(R+L)` stayed comparatively
stable. Every subsequent audit reports the scale-free quantities, not the raw
count.

## Percentile baselining instead of eyeballing a number

A window "looking elevated" is not evidence by itself; the question is
elevated *relative to what*. `baseline_audit.py` and `post_onset_audit.py`
draw hundreds of random same-duration windows from elsewhere in the same
recording (state-matched: awake pool, established-sleep pool) and report
where the window of interest ranks as a percentile. This is what lets a claim
like "this window is more lateralized than typical background" mean something
specific and checkable, instead of resting on how a plot looks.

## Confirming morphology, not just statistics

A detector can produce a statistically clean lateralization signal while
actually detecting artifact that happens to be lateralized (a rotated head
position, a one-sided electrode issue). `waveform_audit.py` peak-aligns every
detection and plots the averaged waveform across posterior, frontal, and eye
channels. The averaged shape should look like a posterior sharp-and-slow-wave
complex, largest at the posterior channels, small at frontal and eye leads,
not the other way around. This is the check that catches "statistically
lateralized" results that are actually "physically implausible."

## Reproducibility

`run_validation_suite.py` reruns the deterministic parts of the suite and
writes a manifest: package versions, SHA-256 hashes of every input, script,
and output file, full command lines, and exit codes. Anyone rerunning the
suite against the same inputs can diff the manifest against a prior run and
know immediately whether anything changed, in the code or in the result.

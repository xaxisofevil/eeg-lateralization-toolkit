#!/usr/bin/env python
"""Run the deterministic validation suite and write a manifest.

This is the clinician handoff runner for reproducing validation artifacts from
local inputs. It records package versions, input hashes, commands, and output
hashes so reruns can be compared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "demo_data" / "report" / "validation"
EDF = ROOT / "demo_data" / "demo_recording.edf"
EVENTS = ROOT / "demo_data" / "demo_events.sqlite"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: Path) -> dict:
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "sha256": sha256(path),
    }


def versions() -> dict:
    out = {"python": sys.version}
    for name in ("numpy", "scipy", "mne", "matplotlib"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            out[name] = f"unavailable: {exc}"
    return out


def run_command(args: list[str]) -> dict:
    print("running", " ".join(args))
    proc = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(proc.stdout)
    return {
        "args": [sys.executable, *args],
        "returncode": proc.returncode,
        "stdout": proc.stdout,
    }


def output_files(include_sweep: bool) -> list[Path]:
    files = [
        REPORT / "exact_right_mark_audit.csv",
        REPORT / "exact_right_candidate_audit.csv",
        REPORT / "related_right_mark_audit.csv",
        REPORT / "mark_match_null_audit.csv",
        REPORT / "sleep_onset_window_audit.csv",
        REPORT / "sleep_related_annotations.csv",
        REPORT / "baseline_audit.csv",
        REPORT / "baseline_audit_summary.csv",
        REPORT / "post_onset_audit.csv",
        REPORT / "post_onset_audit_summary.csv",
        REPORT / "post_onset_bins.csv",
        REPORT / "post_onset_bins" / "tech_sleep_onset_start_bins.png",
        REPORT / "post_onset_bins" / "first_asleep_marker_bins.png",
        REPORT / "waveforms" / "waveform_summary.csv",
        REPORT / "waveforms" / "technician_sleep_onset_clip_waveforms.png",
        REPORT / "waveforms" / "first_30m_after_asleep_marker_waveforms.png",
        REPORT / "waveforms" / "technician_slow_sleep_clip_waveforms.png",
    ]
    if include_sweep:
        files.append(REPORT / "parameter_sweep.csv")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic EEG validation suite.")
    parser.add_argument("--include-sweep", action="store_true", help="also run slow parameter sweep")
    parser.add_argument("--manifest", type=Path, default=REPORT / "validation_manifest.json")
    args = parser.parse_args()

    commands = [
        ["validate_detector.py"],
        ["baseline_audit.py"],
        ["post_onset_audit.py"],
        ["post_onset_bins.py"],
        ["waveform_audit.py"],
    ]
    if args.include_sweep:
        commands.append(["sweep_detector.py", "--null-iterations", "20"])

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "versions": versions(),
        "inputs": {
            "edf": file_record(EDF),
            "events": file_record(EVENTS),
        },
        "scripts": {
            path.name: file_record(path)
            for path in (
                ROOT / "detector.py",
                ROOT / "validate_detector.py",
                ROOT / "baseline_audit.py",
                ROOT / "post_onset_audit.py",
                ROOT / "post_onset_bins.py",
                ROOT / "waveform_audit.py",
                ROOT / "sweep_detector.py",
            )
            if path.exists()
        },
        "commands": [],
        "outputs": {},
    }

    for command in commands:
        result = run_command(command)
        manifest["commands"].append(result)
        if result["returncode"] != 0:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            raise SystemExit(result["returncode"])

    for path in output_files(args.include_sweep):
        if path.exists():
            manifest["outputs"][path.name if path.parent == REPORT else str(path.relative_to(REPORT))] = file_record(path)
        else:
            manifest["outputs"][str(path.relative_to(REPORT))] = {"missing": True}

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()

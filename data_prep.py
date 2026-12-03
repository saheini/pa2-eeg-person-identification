"""
Step 1: Build a segment dataset from the preprocessed LEMON data.

- Selects a fixed channel set (17 or 30 channels, see channel analysis).
- Keeps only subjects that have the full channel set in BOTH recordings (EC and EO).
- Keeps only recordings with the target sampling rate (250 Hz); others are excluded and logged,
  or resampled with --resample.
- Cuts each recording into non-overlapping windows, only within continuous sections
  (never across 'boundary' markers).
- Optionally limits the number of segments per recording (evenly spread over the recording)
  so that the file fits into memory.
- Saves everything to a single .npz file (signals in microvolts, float16).

Example:
    python3 data_prep.py --channels 30 --window 1.0 --max-seg 150 --out data/lemon_30ch_1s.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")

DEFAULT_ROOT = "/Users/saraheini/Documents/ADLS/7. Semester/PA2/Lemon Data"

# 17 channels present in all 404 recordings (common_channels.txt)
CHANNELS_17 = ["F4", "C3", "CP5", "Pz", "P4", "P8", "Oz", "AF3", "C2", "CP3",
               "P5", "P1", "P2", "P6", "PO3", "PO4", "PO8"]
# 30 channels: the 17 plus the 13 channels that are added next according to the
# trade-off analysis (188 of 202 subjects complete)
CHANNELS_30 = CHANNELS_17 + ["F1", "F2", "F3", "AF4", "FC5", "FT7", "C1", "C4", "C5",
                             "CPz", "P3", "POz", "O2"]
CONDITIONS = ("EC", "EO")


def continuous_pieces(raw: mne.io.BaseRaw) -> list[tuple[int, int]]:
    """Continuous sections (start and end sample) between 'boundary' markers."""
    sfreq = raw.info["sfreq"]
    n = raw.n_times
    offset = 0.0 if raw.annotations.orig_time is None else raw.first_time
    cuts = sorted(
        int(round((on - offset) * sfreq))
        for on, desc in zip(raw.annotations.onset, raw.annotations.description)
        if desc.lower().startswith("boundary") and 0 < (on - offset) * sfreq < n
    )
    edges = [0] + cuts + [n]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def segment_starts(raw: mne.io.BaseRaw, n_win: int, max_seg: int | None) -> np.ndarray:
    """Start indices of non-overlapping windows; evenly thinned out if necessary."""
    starts = [s for a, b in continuous_pieces(raw) for s in range(a, b - n_win + 1, n_win)]
    starts = np.asarray(starts, dtype=np.int64)
    if max_seg is not None and len(starts) > max_seg:
        keep = np.unique(np.linspace(0, len(starts) - 1, max_seg).round().astype(int))
        starts = starts[keep]
    return starts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="folder containing the sub-* folders")
    ap.add_argument("--channels", type=int, choices=[17, 30], default=30)
    ap.add_argument("--window", type=float, default=1.0, help="segment length in seconds")
    ap.add_argument("--max-seg", type=int, default=150,
                    help="max. segments per recording (0 = all)")
    ap.add_argument("--sfreq", type=float, default=250.0, help="target sampling rate in Hz")
    ap.add_argument("--resample", action="store_true",
                    help="resample recordings with a different sampling rate instead of excluding them")
    ap.add_argument("--out", default=None, help="output file (.npz)")
    args = ap.parse_args()

    channels = CHANNELS_17 if args.channels == 17 else CHANNELS_30
    max_seg = None if args.max_seg == 0 else args.max_seg
    out = Path(args.out or f"data/lemon_{args.channels}ch_{args.window:g}s.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)

    subject_dirs = sorted(p for p in root.glob("sub-*") if p.is_dir())
    print(f"Subject folders: {len(subject_dirs)} | channel set: {len(channels)} | window: {args.window:g} s")

    X_parts, subj, cond, tstart = [], [], [], []
    excluded = {}

    for i, sdir in enumerate(subject_dirs, 1):
        sid = sdir.name
        raws = {}
        for c in CONDITIONS:
            f = sdir / f"{sid}_{c}.set"
            if not f.exists():
                excluded[sid] = f"{c} file missing"
                break
            raw = mne.io.read_raw_eeglab(f, preload=False)
            missing = [ch for ch in channels if ch not in raw.ch_names]
            if raw.info["sfreq"] != args.sfreq and not args.resample:
                excluded[sid] = f"{c}: sampling rate {raw.info['sfreq']:g} Hz instead of {args.sfreq:g} Hz"
                break
            if missing:
                excluded[sid] = f"{c}: missing channels {missing}"
                break
            raws[c] = raw
        if sid in excluded:
            continue

        for c, raw in raws.items():
            raw.load_data()
            if raw.info["sfreq"] != args.sfreq:
                print(f"  {sid} {c}: resampling {raw.info['sfreq']:g} Hz -> {args.sfreq:g} Hz")
                raw.resample(args.sfreq)
            sfreq = raw.info["sfreq"]
            n_win = int(round(args.window * sfreq))
            data = raw.get_data(picks=channels) * 1e6  # volts -> microvolts, channel order = channels
            starts = segment_starts(raw, n_win, max_seg)
            seg = np.stack([data[:, s:s + n_win] for s in starts]).astype(np.float16)
            X_parts.append(seg)
            subj += [sid] * len(starts)
            cond += [c] * len(starts)
            tstart += list(starts / sfreq)
        if i % 20 == 0:
            print(f"  {i}/{len(subject_dirs)} subjects processed")

    X = np.concatenate(X_parts)
    subj = np.asarray(subj)
    subjects = np.unique(subj)
    y = np.searchsorted(subjects, subj)

    np.savez(out, X=X, y=y, subject=subj, condition=np.asarray(cond),
             t_start=np.asarray(tstart, dtype=np.float32), subjects=subjects,
             channels=np.asarray(channels), sfreq=args.sfreq, window_s=args.window)
    meta = dict(n_segments=int(len(X)), n_subjects=int(len(subjects)), channels=channels,
                sfreq=args.sfreq, window_s=args.window, max_seg_per_recording=max_seg,
                shape=list(X.shape), excluded=excluded)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    print(f"\nSubjects in dataset: {len(subjects)} | excluded: {len(excluded)}")
    for sid, reason in excluded.items():
        if "sampling rate" in reason:
            print(f"  excluded {sid}: {reason}")
    print(f"Segments: {len(X)} | shape: {X.shape} (segments, channels, samples)")
    print(f"Size in memory: {X.nbytes / 1e9:.2f} GB")
    print(f"Saved to: {out.resolve()}")


if __name__ == "__main__":
    main()

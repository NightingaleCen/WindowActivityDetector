"""Suggest labels.csv files from the audio, and point out recordings worth a second look.

The class comes from the recording description (open, close, knock,
open_and_close, background). Event times come from the audio loudness
(20 ms frames) compared with the recording's own noise floor; the
accelerometer is only used as a sanity check. Suggested intervals get the
note "auto". Existing labels.csv files are left alone unless --overwrite.

    uv run python -m host.auto_label data/pilot --match diego_val            # dry run
    uv run python -m host.auto_label data/pilot --match diego_val --write
    uv run python -m host.auto_label data/pilot --compare                    # check against existing labels
"""

from __future__ import annotations

import argparse
import json
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from host.data.labels import LabelInterval, load_labels, save_labels

FRAME_S = 0.02
EXPECTED = {"open": 1, "close": 1, "open_and_close": 2}

# dB above the noise floor to start / keep an event, plus per-class tweaks
START_DB = 14.0
KEEP_DB = 7.0
LOW_SNR_DB = 20.0
MERGE_GAP_S = {"open": 0.35, "close": 0.35, "open_and_close": 0.35, "knock": 0.06}
MIN_LEN_S = {"open": 0.15, "close": 0.10, "open_and_close": 0.10, "knock": 0.04}
PAD_S = (0.05, 0.08)  # before, after
EDGE_S = 0.10


@dataclass
class Proposal:
    rec: Path
    cls: str
    duration_s: float
    intervals: list[LabelInterval] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def _load_audio(rec: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(rec / "audio.wav")) as w:
        sr = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    return a, sr


def _accel_dev(rec: Path, n_frames: int) -> np.ndarray:
    imu = np.genfromtxt(rec / "imu.csv", delimiter=",", names=True)
    t = np.atleast_1d(imu["timestamp_s"])
    mag = np.sqrt(imu["ax_g"] ** 2 + imu["ay_g"] ** 2 + imu["az_g"] ** 2)
    dev = np.abs(mag - np.median(mag))
    out = np.zeros(n_frames)
    idx = np.clip((t / FRAME_S).astype(int), 0, n_frames - 1)
    np.maximum.at(out, idx, dev)
    return out


def _class_from_desc(desc: str) -> str:
    d = desc.lower()
    if "open" in d and "close" in d:
        return "open_and_close"
    for c in ("background", "knock", "open", "close"):
        if c in d:
            return c
    return "unknown"


def _segments(active: np.ndarray) -> list[tuple[int, int]]:
    segs, start = [], None
    for i, v in enumerate(active):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(active)))
    return segs


def propose(rec: Path) -> Proposal:
    meta = json.loads((rec / "meta.json").read_text())
    cls = _class_from_desc(str(meta.get("description", "")))
    a, sr = _load_audio(rec)
    dur = len(a) / sr
    p = Proposal(rec, cls, dur)

    fr = int(sr * FRAME_S)
    n = len(a) // fr
    x = a[: n * fr].reshape(n, fr)
    x = x - x.mean(axis=1, keepdims=True)  # drop DC per frame
    db = 20 * np.log10(np.sqrt((x**2).mean(axis=1)) + 1e-7)
    floor = float(np.percentile(db, 20))
    rel = db - floor
    acc = _accel_dev(rec, n)
    acc_floor = float(np.percentile(acc, 50))

    if cls == "background":
        loud = rel > START_DB + 6
        if loud.any():
            p.flags.append(f"background with loud sounds ({loud.sum() * FRAME_S:.2f} s above floor+{START_DB + 6:.0f} dB): check no event happened")
        return p
    if cls == "unknown":
        p.flags.append(f"cannot infer class from description '{meta.get('description')}'")
        return p

    # start on loud frames, then grow while still above KEEP_DB
    seed = rel > START_DB
    keep = rel > KEEP_DB
    active = np.zeros(n, dtype=bool)
    for s, e in _segments(seed):
        lo, hi = s, e
        while lo > 0 and keep[lo - 1]:
            lo -= 1
        while hi < n and keep[hi]:
            hi += 1
        active[lo:hi] = True

    segs = _segments(active)
    # join segments that are close together
    gap = int(MERGE_GAP_S[cls] / FRAME_S)
    merged: list[list[int]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    min_len = int(MIN_LEN_S[cls] / FRAME_S)
    merged = [m for m in merged if m[1] - m[0] >= min_len]

    def energy(m: list[int]) -> float:
        return float(np.sum(10 ** (rel[m[0] : m[1]] / 10)))

    if cls in EXPECTED:
        want = EXPECTED[cls]
        if len(merged) != want:
            p.flags.append(f"found {len(merged)} sound segments, expected {want}")
        if len(merged) > want:
            ranked = sorted(merged, key=energy, reverse=True)[:want]
            merged = sorted(ranked)
        labels = ["open", "close"] if cls == "open_and_close" else [cls]
        if cls == "open_and_close" and len(merged) == 1:
            labels = ["?"]
    else:  # knock
        labels = ["knock"] * len(merged)
        if not merged:
            p.flags.append("no knock found")

    for m, lab in zip(merged, labels):
        s_t = max(0.0, m[0] * FRAME_S - PAD_S[0])
        e_t = min(dur, m[1] * FRAME_S + PAD_S[1])
        peak = float(rel[m[0] : m[1]].max())
        acc_peak = float(acc[m[0] : m[1]].max())
        where = f"[{s_t:.2f}-{e_t:.2f}s]"
        if lab == "?":
            p.flags.append(f"{where} one segment only: open and close merged or one missing")
            continue
        if m[0] * FRAME_S < EDGE_S:
            p.flags.append(f"{where} {lab} starts at the beginning: event may be cut off")
        if m[1] * FRAME_S > dur - EDGE_S:
            p.flags.append(f"{where} {lab} reaches the end: event may be cut off")
        if peak < LOW_SNR_DB:
            p.flags.append(f"{where} {lab} is quiet (peak {peak:.0f} dB over floor)")
        length = e_t - s_t
        if lab in ("open", "close") and not (0.3 <= length <= 3.5):
            p.flags.append(f"{where} {lab} lasts {length:.2f} s (unusual)")
        if lab == "knock" and length > 0.8:
            p.flags.append(f"{where} knock lasts {length:.2f} s: several knocks merged?")
        if acc_peak < 3 * max(acc_floor, 1e-4) and lab != "knock":
            p.flags.append(f"{where} {lab} has no accelerometer response")
        p.intervals.append(LabelInterval(round(s_t, 3), round(e_t, 3), lab, "auto"))

    # loud bits outside every label might be a missed event
    covered = np.zeros(n, dtype=bool)
    for iv in p.intervals:
        covered[int(iv.start_s / FRAME_S) : int(np.ceil(iv.end_s / FRAME_S))] = True
    stray = (rel > START_DB + 4) & ~covered
    if stray.sum() * FRAME_S >= 0.06:
        t0 = np.argmax(stray) * FRAME_S
        p.flags.append(f"loud sound outside labels near {t0:.2f}s ({stray.sum() * FRAME_S:.2f} s): extra event?")
    return p


def _iou(a: LabelInterval, b: LabelInterval) -> float:
    inter = max(0.0, min(a.end_s, b.end_s) - max(a.start_s, b.start_s))
    union = max(a.end_s, b.end_s) - min(a.start_s, b.start_s)
    return inter / union if union > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="directory with recording folders (or one recording)")
    ap.add_argument("--match", default="", help="only recordings whose folder name contains this text")
    ap.add_argument("--write", action="store_true", help="write labels.csv (skips recordings that already have one)")
    ap.add_argument("--overwrite", action="store_true", help="with --write, replace existing labels.csv")
    ap.add_argument("--compare", action="store_true", help="compare proposals with existing labels.csv")
    args = ap.parse_args()

    recs = [args.root] if (args.root / "meta.json").exists() else sorted(d for d in args.root.iterdir() if (d / "meta.json").exists())
    recs = [r for r in recs if args.match in r.name]
    if not recs:
        raise SystemExit("no recordings found")

    n_flag = n_written = 0
    cmp_hits = cmp_total = cmp_extra = 0
    for rec in recs:
        p = propose(rec)
        status, existing = load_labels(rec)
        if args.compare:
            if status == "unlabeled":
                continue
            for ex in existing:
                if ex.label == "ignore":
                    continue
                cmp_total += 1
                if any(iv.label == ex.label and _iou(iv, ex) >= 0.3 for iv in p.intervals):
                    cmp_hits += 1
            cmp_extra += sum(1 for iv in p.intervals if not any(_iou(iv, ex) >= 0.3 for ex in existing))
            continue

        mark = "CHECK" if p.flags else "ok"
        labs = ", ".join(f"{iv.label} {iv.start_s:.2f}-{iv.end_s:.2f}" for iv in p.intervals) or "(no events)"
        print(f"[{mark:7}] {rec.name}  ({p.duration_s:.1f}s)  {labs}")
        for f in p.flags:
            print(f"            - {f}")
        n_flag += bool(p.flags)
        if args.write and p.cls != "unknown":
            if status != "unlabeled" and not args.overwrite:
                print("            (already has labels.csv, skipped)")
                continue
            save_labels(rec, p.intervals, duration_s=p.duration_s)
            n_written += 1

    if args.compare:
        print(f"existing events recovered (same label, IoU>=0.3): {cmp_hits}/{cmp_total}; proposals with no match: {cmp_extra}")
    else:
        print(f"\n{len(recs)} recordings, {n_flag} to review" + (f", {n_written} labels.csv written" if args.write else " (dry run, nothing written)"))


if __name__ == "__main__":
    main()

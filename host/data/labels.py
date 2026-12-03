"""Interval label storage, validation, and summary helpers (labels.csv)."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

LABELS_FILENAME = "labels.csv"

LABEL_CLASSES: tuple[str, ...] = ("open", "close", "knock", "ignore")

LABEL_COLORS: dict[str, dict[str, str]] = {
    "open": {
        "line": "#10b981",
        "fill": "rgba(16, 185, 129, 0.22)",
        "badge_bg": "rgba(16, 185, 129, 0.16)",
        "badge_text": "#059669",
    },
    "close": {
        "line": "#3b82f6",
        "fill": "rgba(59, 130, 246, 0.22)",
        "badge_bg": "rgba(59, 130, 246, 0.16)",
        "badge_text": "#2563eb",
    },
    "knock": {
        "line": "#f97316",
        "fill": "rgba(249, 115, 22, 0.24)",
        "badge_bg": "rgba(249, 115, 22, 0.16)",
        "badge_text": "#ea580c",
    },
    "ignore": {
        "line": "#64748b",
        "fill": "rgba(100, 116, 139, 0.24)",
        "badge_bg": "rgba(100, 116, 139, 0.16)",
        "badge_text": "#475569",
    },
}

LabelStatus = Literal["unlabeled", "background_only", "labeled"]


@dataclass
class LabelInterval:
    """Single annotated event interval in seconds on the recording timeline."""

    start_s: float
    end_s: float
    label: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_s": round(float(self.start_s), 3),
            "end_s": round(float(self.end_s), 3),
            "label": self.label,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LabelInterval:
        return cls(
            start_s=float(data["start_s"]),
            end_s=float(data["end_s"]),
            label=str(data["label"]).strip(),
            note=str(data.get("note", "") or "").strip(),
        )


def labels_csv_path(recording_dir: str | Path) -> Path:
    return Path(recording_dir) / LABELS_FILENAME


def load_labels(recording_dir: str | Path) -> tuple[LabelStatus, list[LabelInterval]]:
    """Load labels.csv from a recording folder.

    Returns:
        (status, intervals) where status is:
        - "unlabeled": labels.csv does not exist
        - "background_only": labels.csv exists with header only (0 intervals)
        - "labeled": labels.csv exists with >= 1 intervals
    """
    path = labels_csv_path(recording_dir)
    if not path.exists():
        return "unlabeled", []

    intervals: list[LabelInterval] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or not row.get("start_s") or not row.get("end_s"):
                continue
            label = str(row.get("label", "")).strip()
            if not label:
                continue
            intervals.append(
                LabelInterval(
                    start_s=float(row["start_s"]),
                    end_s=float(row["end_s"]),
                    label=label,
                    note=str(row.get("note", "") or "").strip(),
                )
            )

    intervals.sort(key=lambda iv: (iv.start_s, iv.end_s))
    status: LabelStatus = "labeled" if intervals else "background_only"
    return status, intervals


def get_label_status(recording_dir: str | Path) -> LabelStatus:
    """Fast check of a recording's label status."""
    status, _ = load_labels(recording_dir)
    return status


def validate_intervals(
    intervals: Sequence[LabelInterval],
    *,
    duration_s: float | None = None,
) -> tuple[list[LabelInterval], list[str]]:
    """Validate, clamp, and sort label intervals; return (cleaned, warnings)."""
    cleaned: list[LabelInterval] = []
    warnings: list[str] = []

    for idx, iv in enumerate(intervals):
        label = iv.label.strip()
        if label not in LABEL_CLASSES:
            raise ValueError(
                f"Interval #{idx + 1} has invalid label '{label}'. "
                f"Expected one of: {', '.join(LABEL_CLASSES)}."
            )

        start = round(max(0.0, float(iv.start_s)), 3)
        end = round(float(iv.end_s), 3)
        if duration_s is not None and duration_s > 0:
            end = round(min(end, float(duration_s)), 3)

        if end <= start:
            raise ValueError(
                f"Interval #{idx + 1} ({label}) must have end_s > start_s "
                f"(got {start:.3f} -> {end:.3f})."
            )

        cleaned.append(
            LabelInterval(
                start_s=start,
                end_s=end,
                label=label,
                note=iv.note.strip(),
            )
        )

    cleaned.sort(key=lambda item: (item.start_s, item.end_s))

    for i in range(1, len(cleaned)):
        prev = cleaned[i - 1]
        curr = cleaned[i]
        if curr.start_s < prev.end_s - 1e-6:
            warnings.append(
                f"Overlapping intervals: {prev.label} [{prev.start_s:.2f}, {prev.end_s:.2f}] "
                f"and {curr.label} [{curr.start_s:.2f}, {curr.end_s:.2f}]"
            )

    return cleaned, warnings


def save_labels(
    recording_dir: str | Path,
    intervals: Sequence[LabelInterval],
    *,
    duration_s: float | None = None,
) -> tuple[LabelStatus, list[LabelInterval], list[str]]:
    """Atomically save labels.csv for a recording folder.

    Saving an empty list marks the recording as reviewed & background_only.
    """
    rec_path = Path(recording_dir)
    if not (rec_path / "meta.json").exists():
        raise FileNotFoundError(f"Not a valid recording directory (missing meta.json): {rec_path}")

    cleaned, warnings = validate_intervals(intervals, duration_s=duration_s)

    target = labels_csv_path(rec_path)
    tmp = target.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s", "label", "note"])
        for iv in cleaned:
            writer.writerow([f"{iv.start_s:.3f}", f"{iv.end_s:.3f}", iv.label, iv.note])
    tmp.replace(target)

    status: LabelStatus = "labeled" if cleaned else "background_only"
    return status, cleaned, warnings


def clear_labels(recording_dir: str | Path) -> bool:
    """Delete labels.csv so the recording reverts to 'unlabeled'."""
    path = labels_csv_path(recording_dir)
    if path.exists():
        path.unlink()
        return True
    return False


def summarize_labels(
    status: LabelStatus, intervals: Sequence[LabelInterval]
) -> dict[str, Any]:
    """Return class counts and compact human-readable label summary."""
    counts = Counter(iv.label for iv in intervals)
    ordered_counts = {cls: counts[cls] for cls in LABEL_CLASSES if counts[cls] > 0}

    if status == "unlabeled":
        text = "unlabeled"
    elif status == "background_only":
        text = "bg-only"
    else:
        text = ", ".join(f"{k}×{v}" for k, v in ordered_counts.items())

    return {
        "status": status,
        "count": len(intervals),
        "counts": ordered_counts,
        "summary": text,
    }

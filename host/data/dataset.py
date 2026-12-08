"""Modular, framework-agnostic dataset and windowing layer for audio + IMU recordings.

Design goals:
- Pure NumPy + stdlib core (no hard dependency on TensorFlow, PyTorch, or scikit-learn).
- Source-aware indexing so experiments can start with one dataset (e.g. ``dataset_peng``)
  and seamlessly add or compare other datasets (e.g. ``dataset_alberto``).
- Pluggable windowing strategies, labeling rules, and feature/tensor transforms.
- Leakage-safe splitting by recording, session, window, or data source.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

import numpy as np

from host.data.io import Recording, list_recordings, load_recording, load_recording_meta
from host.data.labels import LabelInterval, LabelStatus, load_labels

DEFAULT_CLASSES: tuple[str, ...] = ("background", "open", "close", "knock")
IMU_CHANNELS: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")


# ---------------------------------------------------------------------------
# 1. Recording-level index (lightweight metadata before loading waveforms)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordingEntry:
    """Metadata descriptor for one recording directory on disk."""

    path: Path
    source: str
    recording_id: str
    window_id: str
    session_id: str
    label_status: LabelStatus
    duration_s: float
    meta: dict[str, Any] = field(repr=False)


def _extract_duration_s(meta: dict[str, Any]) -> float:
    dur = meta.get("duration")
    if isinstance(dur, dict):
        for key in ("audio_s", "board_s", "host_s"):
            val = dur.get(key)
            if val is not None:
                return float(val)
    for key in ("duration_s", "actual_duration_s"):
        val = meta.get(key)
        if val is not None:
            return float(val)
    return 0.0


def _resolve_source_dir(source: str | Path, data_root: str | Path) -> tuple[str, Path]:
    candidate = Path(source)
    if candidate.exists():
        return candidate.name, candidate
    rel = Path(data_root) / source
    if rel.exists():
        return Path(source).as_posix(), rel
    raise FileNotFoundError(
        f"Dataset source not found: {source!r} (checked {candidate} and {rel})"
    )


def discover_recordings(
    sources: str | Path | Sequence[str | Path],
    *,
    data_root: str | Path = "data",
    include_unlabeled: bool = False,
    predicate: Callable[[RecordingEntry], bool] | None = None,
) -> list[RecordingEntry]:
    """Discover recordings across one or more dataset folders without loading audio/IMU."""
    source_list = (
        [sources] if isinstance(sources, (str, Path)) else list(sources)
    )
    entries: list[RecordingEntry] = []

    for src in source_list:
        source_name, src_dir = _resolve_source_dir(src, data_root)
        for rec_dir in sorted(list_recordings(src_dir)):
            meta = load_recording_meta(rec_dir)
            status, _ = load_labels(rec_dir)
            if not include_unlabeled and status == "unlabeled":
                continue

            entry = RecordingEntry(
                path=rec_dir,
                source=source_name,
                recording_id=str(meta.get("recording_id") or rec_dir.name),
                window_id=str(meta.get("window_id") or ""),
                session_id=str(meta.get("session_id") or ""),
                label_status=status,
                duration_s=_extract_duration_s(meta),
                meta=meta,
            )
            if predicate is None or predicate(entry):
                entries.append(entry)

    return entries


# ---------------------------------------------------------------------------
# 2. Window sample representation
# ---------------------------------------------------------------------------


@dataclass
class WindowSample:
    """A single time-aligned audio + IMU window sliced from a Recording."""

    audio: np.ndarray  # int16, shape (N_audio,)
    audio_sample_rate: int
    imu: dict[str, np.ndarray]  # keys: t (relative s), ax, ay, az, gx, gy, gz
    label: str
    start_s: float
    end_s: float
    source: str
    recording_id: str
    window_id: str = ""
    session_id: str = ""
    imu_rest_baseline: tuple[float, float, float] | None = None
    overlap_by_label: dict[str, float] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def audio_float(self) -> np.ndarray:
        """Audio normalized to [-1.0, 1.0] as float32."""
        return self.audio.astype(np.float32) / 32768.0

    @property
    def dynamic_accel_magnitude(self) -> np.ndarray:
        """Gravity-baseline-removed 3D acceleration magnitude in g."""
        ax = self.imu["ax"]
        ay = self.imu["ay"]
        az = self.imu["az"]
        if len(ax) == 0:
            return np.empty(0, dtype=np.float32)
        if self.imu_rest_baseline is not None:
            bx, by, bz = self.imu_rest_baseline
        else:
            bx = float(np.median(ax))
            by = float(np.median(ay))
            bz = float(np.median(az))
        return np.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2).astype(
            np.float32
        )

    def imu_matrix(
        self,
        channels: Sequence[str] = IMU_CHANNELS,
        *,
        target_len: int | None = None,
        remove_accel_baseline: bool = False,
    ) -> np.ndarray:
        """Return IMU channels as float32 array of shape (T, C).

        If ``target_len`` is provided, linearly resamples each channel onto a uniform
        time grid over ``[0, duration_s]`` (useful for fixed-shape sequence models).
        """
        t = self.imu["t"]
        cols: list[np.ndarray] = []
        bx, by, bz = self.imu_rest_baseline or (0.0, 0.0, 0.0)
        baseline_map = {"ax": bx, "ay": by, "az": bz}

        if target_len is not None:
            grid = np.linspace(0.0, max(self.duration_s, 1e-6), target_len)
            for ch in channels:
                arr = self.imu[ch].astype(np.float32, copy=False)
                if remove_accel_baseline and ch in baseline_map:
                    arr = arr - baseline_map[ch]
                if len(arr) == 0:
                    cols.append(np.zeros(target_len, dtype=np.float32))
                elif len(arr) == 1:
                    cols.append(np.full(target_len, float(arr[0]), dtype=np.float32))
                else:
                    cols.append(np.interp(grid, t, arr).astype(np.float32))
        else:
            for ch in channels:
                arr = self.imu[ch].astype(np.float32, copy=False)
                if remove_accel_baseline and ch in baseline_map:
                    arr = arr - baseline_map[ch]
                cols.append(arr)

        if not cols:
            return np.empty((target_len or len(t), 0), dtype=np.float32)
        return np.stack(cols, axis=-1)

    def meta_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "recording_id": self.recording_id,
            "window_id": self.window_id,
            "session_id": self.session_id,
            "label": self.label,
            "start_s": round(self.start_s, 4),
            "end_s": round(self.end_s, 4),
            "duration_s": round(self.duration_s, 4),
        }


def _slice_recording_window(
    rec: Recording,
    entry: RecordingEntry,
    *,
    start_s: float,
    end_s: float,
    label: str,
    imu_rest_baseline: tuple[float, float, float] | None,
    overlap_by_label: dict[str, float],
) -> WindowSample:
    sr = rec.audio_sample_rate
    expected_samples = int(round((end_s - start_s) * sr))
    a_start = max(0, int(round(start_s * sr)))
    a_end = a_start + expected_samples
    audio_slice = rec.audio[a_start:a_end]
    if len(audio_slice) < expected_samples:
        pad = np.zeros(expected_samples - len(audio_slice), dtype=rec.audio.dtype)
        audio_slice = np.concatenate([audio_slice, pad])

    imu_t = rec.imu["t"]
    i_start = int(np.searchsorted(imu_t, start_s, side="left"))
    i_end = int(np.searchsorted(imu_t, end_s, side="right"))
    imu_slice = {
        "t": (imu_t[i_start:i_end] - start_s).astype(np.float64),
        **{ch: rec.imu[ch][i_start:i_end].copy() for ch in IMU_CHANNELS},
    }

    return WindowSample(
        audio=audio_slice.copy(),
        audio_sample_rate=sr,
        imu=imu_slice,
        label=label,
        start_s=start_s,
        end_s=end_s,
        source=entry.source,
        recording_id=entry.recording_id,
        window_id=entry.window_id,
        session_id=entry.session_id,
        imu_rest_baseline=imu_rest_baseline,
        overlap_by_label=overlap_by_label,
    )


def _compute_recording_imu_baseline(
    rec: Recording,
) -> tuple[float, float, float] | None:
    if len(rec.imu["ax"]) == 0:
        return None
    return (
        float(np.median(rec.imu["ax"])),
        float(np.median(rec.imu["ay"])),
        float(np.median(rec.imu["az"])),
    )


# ---------------------------------------------------------------------------
# 3. Pluggable labeling rules and window slicers
# ---------------------------------------------------------------------------


def compute_interval_overlaps(
    start_s: float,
    end_s: float,
    intervals: Sequence[LabelInterval],
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (overlap_s_by_label, max_event_coverage_by_label) for a window."""
    overlap_s: dict[str, float] = defaultdict(float)
    max_coverage: dict[str, float] = defaultdict(float)

    for iv in intervals:
        ov = min(end_s, iv.end_s) - max(start_s, iv.start_s)
        if ov > 0.0:
            overlap_s[iv.label] += ov
            ev_len = max(iv.end_s - iv.start_s, 1e-6)
            cov = ov / ev_len
            if cov > max_coverage[iv.label]:
                max_coverage[iv.label] = cov

    return dict(overlap_s), dict(max_coverage)


class WindowLabelRule(Protocol):
    """Assigns a class label to a window, or returns None to skip/drop it."""

    def __call__(
        self,
        start_s: float,
        end_s: float,
        intervals: Sequence[LabelInterval],
    ) -> tuple[str | None, dict[str, float]]: ...


@dataclass
class OverlapLabelRule:
    """Flexible interval-overlap labeling rule for both short (knock) and long events.

    A window is assigned to an event label if EITHER:
    - ``overlap_s / window_s >= min_window_ratio`` (window is sufficiently filled), OR
    - ``overlap_s / event_len >= min_event_coverage`` (most of a short event sits inside).

    Windows touching an ``ignore`` interval (when ``drop_ignore=True``) or partially
    overlapping an event without meeting the threshold (when ``drop_ambiguous=True``)
    return ``None`` and are excluded from the dataset.
    """

    min_window_ratio: float = 0.4
    min_event_coverage: float = 0.6
    max_bg_overlap_s: float = 0.0
    background_label: str = "background"
    ignore_label: str = "ignore"
    drop_ignore: bool = True
    drop_ambiguous: bool = True

    def __call__(
        self,
        start_s: float,
        end_s: float,
        intervals: Sequence[LabelInterval],
    ) -> tuple[str | None, dict[str, float]]:
        win_len = max(end_s - start_s, 1e-6)
        overlap_s, max_cov = compute_interval_overlaps(start_s, end_s, intervals)

        if self.drop_ignore and overlap_s.get(self.ignore_label, 0.0) > 0.0:
            return None, overlap_s

        event_overlaps = {
            k: v for k, v in overlap_s.items() if k != self.ignore_label
        }
        if not event_overlaps:
            return self.background_label, overlap_s

        best_label, best_ov = max(event_overlaps.items(), key=lambda kv: kv[1])
        win_ratio = best_ov / win_len
        ev_cov = max_cov.get(best_label, 0.0)

        if win_ratio >= self.min_window_ratio or ev_cov >= self.min_event_coverage:
            return best_label, overlap_s

        if best_ov <= self.max_bg_overlap_s:
            return self.background_label, overlap_s

        return (None if self.drop_ambiguous else self.background_label), overlap_s


class WindowSlicer(Protocol):
    """Converts a Recording into a list of WindowSamples."""

    def slice(
        self, recording: Recording, entry: RecordingEntry
    ) -> list[WindowSample]: ...


@dataclass
class SlidingWindowSlicer:
    """Fixed-length sliding window slicer (mirrors real-time streaming inference)."""

    window_s: float = 1.0
    stride_s: float = 0.25
    label_rule: WindowLabelRule = field(default_factory=OverlapLabelRule)
    include_tail: bool = False

    def slice(
        self, recording: Recording, entry: RecordingEntry
    ) -> list[WindowSample]:
        total_s = len(recording.audio) / float(recording.audio_sample_rate)
        if total_s < self.window_s:
            return []

        baseline = _compute_recording_imu_baseline(recording)
        samples: list[WindowSample] = []

        starts: list[float] = []
        t = 0.0
        eps = 1e-9
        while t + self.window_s <= total_s + eps:
            starts.append(t)
            t += self.stride_s

        if self.include_tail and (not starts or starts[-1] + self.window_s < total_s - eps):
            starts.append(max(0.0, total_s - self.window_s))

        for start_s in starts:
            end_s = start_s + self.window_s
            label, overlaps = self.label_rule(start_s, end_s, recording.labels)
            if label is None:
                continue
            samples.append(
                _slice_recording_window(
                    recording,
                    entry,
                    start_s=start_s,
                    end_s=end_s,
                    label=label,
                    imu_rest_baseline=baseline,
                    overlap_by_label=overlaps,
                )
            )
        return samples


@dataclass
class EventCenteredSlicer:
    """Slices one window centered on each labeled event plus clean background windows.

    Useful in early feature & distribution exploration so every event contributes
    equally regardless of stride.
    """

    window_s: float = 1.0
    bg_stride_s: float = 1.0
    bg_margin_s: float = 0.25
    include_background: bool = True
    background_label: str = "background"
    ignore_label: str = "ignore"

    def slice(
        self, recording: Recording, entry: RecordingEntry
    ) -> list[WindowSample]:
        total_s = len(recording.audio) / float(recording.audio_sample_rate)
        if total_s < self.window_s:
            return []

        baseline = _compute_recording_imu_baseline(recording)
        samples: list[WindowSample] = []

        for iv in recording.labels:
            if iv.label == self.ignore_label:
                continue
            center = 0.5 * (iv.start_s + iv.end_s)
            start_s = min(max(0.0, center - 0.5 * self.window_s), total_s - self.window_s)
            end_s = start_s + self.window_s
            overlaps, _ = compute_interval_overlaps(start_s, end_s, recording.labels)
            samples.append(
                _slice_recording_window(
                    recording,
                    entry,
                    start_s=start_s,
                    end_s=end_s,
                    label=iv.label,
                    imu_rest_baseline=baseline,
                    overlap_by_label=overlaps,
                )
            )

        if self.include_background:
            t = 0.0
            eps = 1e-9
            while t + self.window_s <= total_s + eps:
                start_s = t
                end_s = t + self.window_s
                overlaps, _ = compute_interval_overlaps(
                    start_s - self.bg_margin_s,
                    end_s + self.bg_margin_s,
                    recording.labels,
                )
                if not overlaps:
                    samples.append(
                        _slice_recording_window(
                            recording,
                            entry,
                            start_s=start_s,
                            end_s=end_s,
                            label=self.background_label,
                            imu_rest_baseline=baseline,
                            overlap_by_label={},
                        )
                    )
                t += self.bg_stride_s

        return samples


# ---------------------------------------------------------------------------
# 4. Dataset container, transforms, splitting, and optional framework adapters
# ---------------------------------------------------------------------------


@dataclass
class MaterializedDataset:
    """Output of applying a transform to a WindowDataset (pure NumPy arrays)."""

    X: np.ndarray
    y: np.ndarray
    classes: tuple[str, ...]
    meta: list[dict[str, Any]]
    feature_names: list[str] | None = None

    @property
    def labels(self) -> list[str]:
        return [self.classes[int(idx)] for idx in self.y]

    def to_dataframe(self) -> Any:
        """Convert 2D tabular features + metadata into a pandas DataFrame (if installed)."""
        import pandas as pd  # Lazy import so pandas remains optional

        if self.X.ndim != 2:
            raise ValueError(
                f"to_dataframe() requires 2D tabular X, got shape {self.X.shape}"
            )
        cols = self.feature_names or [f"f{i}" for i in range(self.X.shape[1])]
        df_feat = pd.DataFrame(self.X, columns=cols)
        df_meta = pd.DataFrame(self.meta)
        return pd.concat([df_meta, df_feat], axis=1)


class WindowDataset:
    """In-memory collection of WindowSamples with filtering, splitting, and transforms."""

    def __init__(
        self,
        samples: Sequence[WindowSample],
        *,
        classes: Sequence[str] = DEFAULT_CLASSES,
    ) -> None:
        self.samples: list[WindowSample] = list(samples)
        self.classes: tuple[str, ...] = tuple(classes)
        self.label_to_id: dict[str, int] = {
            name: idx for idx, name in enumerate(self.classes)
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> WindowSample:
        return self.samples[idx]

    def __iter__(self) -> Iterable[WindowSample]:
        return iter(self.samples)

    def filter(
        self,
        *,
        sources: Sequence[str] | None = None,
        labels: Sequence[str] | None = None,
        recording_ids: Sequence[str] | None = None,
        predicate: Callable[[WindowSample], bool] | None = None,
    ) -> WindowDataset:
        src_set = set(sources) if sources is not None else None
        lbl_set = set(labels) if labels is not None else None
        rec_set = set(recording_ids) if recording_ids is not None else None

        kept = [
            s
            for s in self.samples
            if (src_set is None or s.source in src_set)
            and (lbl_set is None or s.label in lbl_set)
            and (rec_set is None or s.recording_id in rec_set)
            and (predicate is None or predicate(s))
        ]
        return WindowDataset(kept, classes=self.classes)

    def subsample_background(
        self,
        *,
        max_ratio_to_events: float = 1.0,
        background_label: str = "background",
        seed: int = 42,
    ) -> WindowDataset:
        """Downsample background windows relative to total non-background windows."""
        bg = [s for s in self.samples if s.label == background_label]
        events = [s for s in self.samples if s.label != background_label]
        if not bg or not events:
            return WindowDataset(self.samples, classes=self.classes)

        max_bg = max(1, int(round(len(events) * max_ratio_to_events)))
        if len(bg) <= max_bg:
            return WindowDataset(self.samples, classes=self.classes)

        rng = np.random.default_rng(seed)
        chosen_idx = sorted(rng.choice(len(bg), size=max_bg, replace=False).tolist())
        kept = events + [bg[i] for i in chosen_idx]
        return WindowDataset(kept, classes=self.classes)

    def summary(self) -> dict[str, Any]:
        by_label = Counter(s.label for s in self.samples)
        by_source = Counter(s.source for s in self.samples)
        by_source_label: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for s in self.samples:
            by_source_label[s.source][s.label] += 1

        return {
            "total_windows": len(self.samples),
            "by_label": {c: by_label[c] for c in self.classes if by_label[c] > 0},
            "by_source": dict(by_source),
            "by_source_and_label": {
                src: {c: counts[c] for c in self.classes if counts[c] > 0}
                for src, counts in by_source_label.items()
            },
            "num_recordings": len({s.recording_id for s in self.samples}),
        }

    def split_by_source(
        self,
        train_sources: Sequence[str],
        test_sources: Sequence[str],
    ) -> tuple[WindowDataset, WindowDataset]:
        """Split cleanly across data sources (e.g. Peng train -> Alberto test)."""
        return (
            self.filter(sources=train_sources),
            self.filter(sources=test_sources),
        )

    def split_by_group(
        self,
        *,
        group_key: str = "recording_id",
        test_ratio: float = 0.2,
        seed: int = 42,
    ) -> tuple[WindowDataset, WindowDataset]:
        """Leakage-safe train/test split keeping all windows of a group together."""
        groups = sorted({getattr(s, group_key) for s in self.samples})
        if len(groups) < 2:
            raise ValueError(
                f"Need at least 2 distinct {group_key!r} values to split, got {len(groups)}"
            )
        rng = np.random.default_rng(seed)
        perm = list(groups)
        rng.shuffle(perm)
        n_test = max(1, min(len(groups) - 1, int(round(len(groups) * test_ratio))))
        test_groups = set(perm[:n_test])

        train_samples = [s for s in self.samples if getattr(s, group_key) not in test_groups]
        test_samples = [s for s in self.samples if getattr(s, group_key) in test_groups]
        return (
            WindowDataset(train_samples, classes=self.classes),
            WindowDataset(test_samples, classes=self.classes),
        )

    def split_by_time_block(
        self,
        *,
        test_ratio: float = 0.25,
        gap_s: float = 1.5,
        background_label: str = "background",
    ) -> tuple[WindowDataset, WindowDataset, dict[str, float]]:
        """Chronological split inside each recording with an embargo gap.

        For each recording, places the cut near ``(1 - test_ratio) * max_end_s``
        preferring a quiet ``background`` window center so an event is not sliced
        in half. Any window overlapping ``[cut - gap_s/2, cut + gap_s/2]`` is
        dropped to guarantee zero sliding-window overlap between train and test.

        Returns ``(train_ds, test_ds, cut_points_by_recording_id)``.
        """
        by_rec: dict[str, list[WindowSample]] = defaultdict(list)
        for s in self.samples:
            by_rec[s.recording_id].append(s)

        train_samples: list[WindowSample] = []
        test_samples: list[WindowSample] = []
        cut_points: dict[str, float] = {}
        half_gap = 0.5 * max(0.0, gap_s)

        for rec_id, rec_samples in by_rec.items():
            rec_samples.sort(key=lambda s: (s.start_s, s.end_s))
            t_min = rec_samples[0].start_s
            t_max = max(s.end_s for s in rec_samples)
            target_cut = t_min + (1.0 - test_ratio) * (t_max - t_min)

            # Prefer cutting at the midpoint of a background window closest to target_cut
            bg_centers = [
                0.5 * (s.start_s + s.end_s)
                for s in rec_samples
                if s.label == background_label and not s.overlap_by_label
            ]
            if bg_centers:
                cut_s = min(bg_centers, key=lambda c: abs(c - target_cut))
            else:
                cut_s = target_cut

            cut_points[rec_id] = round(cut_s, 3)
            for s in rec_samples:
                if s.end_s <= cut_s - half_gap:
                    train_samples.append(s)
                elif s.start_s >= cut_s + half_gap:
                    test_samples.append(s)
                # Windows overlapping the embargo zone are dropped to prevent leakage.

        return (
            WindowDataset(train_samples, classes=self.classes),
            WindowDataset(test_samples, classes=self.classes),
            cut_points,
        )

    def apply(
        self,
        transform: Callable[[WindowSample], Any],
        *,
        dtype: np.dtype[Any] | type = np.float32,
    ) -> MaterializedDataset:
        """Apply any feature extractor (returning dict) or tensor transform (returning ndarray)."""
        if not self.samples:
            return MaterializedDataset(
                X=np.empty((0, 0), dtype=dtype),
                y=np.empty((0,), dtype=np.int64),
                classes=self.classes,
                meta=[],
                feature_names=None,
            )

        y = np.asarray(
            [self.label_to_id[s.label] for s in self.samples], dtype=np.int64
        )
        meta = [s.meta_dict() for s in self.samples]
        outputs = [transform(s) for s in self.samples]

        first = outputs[0]
        if isinstance(first, dict):
            feature_names = list(first.keys())
            X = np.asarray(
                [[float(row[name]) for name in feature_names] for row in outputs],
                dtype=dtype,
            )
            return MaterializedDataset(
                X=X,
                y=y,
                classes=self.classes,
                meta=meta,
                feature_names=feature_names,
            )

        X = np.stack([np.asarray(arr, dtype=dtype) for arr in outputs], axis=0)
        return MaterializedDataset(
            X=X,
            y=y,
            classes=self.classes,
            meta=meta,
            feature_names=None,
        )

    def to_tf_dataset(
        self,
        transform: Callable[[WindowSample], Any],
        *,
        batch_size: int = 32,
        shuffle: bool = False,
        seed: int = 42,
    ) -> Any:
        """Optional lazy adapter to ``tf.data.Dataset`` (imports TensorFlow only when called)."""
        import tensorflow as tf  # Lazy import

        mat = self.apply(transform)
        ds = tf.data.Dataset.from_tensor_slices((mat.X, mat.y))
        if shuffle:
            ds = ds.shuffle(buffer_size=max(1, len(mat.y)), seed=seed)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_window_dataset(
    sources: str | Path | Sequence[str | Path],
    slicer: WindowSlicer | None = None,
    *,
    data_root: str | Path = "data",
    classes: Sequence[str] = DEFAULT_CLASSES,
    include_unlabeled: bool = False,
    entry_predicate: Callable[[RecordingEntry], bool] | None = None,
) -> WindowDataset:
    """High-level entry point: discover recordings, load them, and slice into windows."""
    active_slicer = slicer or SlidingWindowSlicer()
    entries = discover_recordings(
        sources,
        data_root=data_root,
        include_unlabeled=include_unlabeled,
        predicate=entry_predicate,
    )

    all_samples: list[WindowSample] = []
    class_set = set(classes)
    for entry in entries:
        rec = load_recording(entry.path)
        for sample in active_slicer.slice(rec, entry):
            if sample.label in class_set:
                all_samples.append(sample)

    return WindowDataset(all_samples, classes=classes)

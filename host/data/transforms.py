"""Pluggable, composable transform interfaces for feature and sequence experiments.

Keep concrete experimental features in notebooks or dedicated feature modules; this
file provides the lightweight abstract protocols and composition helpers so any
feature extractor (time-domain, FFT, streaming frame summaries, or sequence tensors)
plugs directly into ``WindowDataset.apply(...)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from host.data.dataset import WindowSample


class SampleTransform(Protocol):
    """Generic callable mapping one WindowSample to a dict of features or an ndarray."""

    def __call__(self, sample: WindowSample) -> Any: ...


class FeatureExtractor(Protocol):
    """Callable mapping one WindowSample to a flat dict of named scalar features."""

    def __call__(self, sample: WindowSample) -> dict[str, float]: ...


@dataclass
class FunctionExtractor:
    """Wrap any plain Python function ``fn(sample) -> dict[str, float]`` with optional prefix."""

    fn: Callable[[WindowSample], dict[str, float]]
    prefix: str = ""

    def __call__(self, sample: WindowSample) -> dict[str, float]:
        raw = self.fn(sample)
        if not self.prefix:
            return {k: float(v) for k, v in raw.items()}
        return {f"{self.prefix}{k}": float(v) for k, v in raw.items()}


@dataclass
class FeatureUnion:
    """Compose multiple FeatureExtractors into one flat feature dictionary.

    Raises ``KeyError`` if two extractors emit the same feature name without a prefix,
    preventing silent feature collisions during experiments.
    """

    extractors: Sequence[FeatureExtractor]

    def __call__(self, sample: WindowSample) -> dict[str, float]:
        merged: dict[str, float] = {}
        for extractor in self.extractors:
            feats = extractor(sample)
            for key, val in feats.items():
                if key in merged:
                    raise KeyError(
                        f"Duplicate feature name {key!r} in FeatureUnion. "
                        "Use a prefix or rename one of the extractors."
                    )
                merged[key] = float(val)
        return merged


@dataclass
class AudioFrameSequenceTransform:
    """Slice a window's audio into fixed sub-frames and apply a per-frame reducer.

    Mirrors memory-constrained streaming on Arduino: instead of keeping raw 16 kHz audio,
    each short frame (e.g. 16 ms or 32 ms) is reduced to a small vector of frame features,
    producing a ``(T_frames, C)`` float32 sequence tensor.
    """

    frame_fn: Callable[[np.ndarray, int], np.ndarray | Sequence[float]]
    frame_ms: float = 32.0
    hop_ms: float | None = None
    use_float_audio: bool = True

    def __call__(self, sample: WindowSample) -> np.ndarray:
        sr = sample.audio_sample_rate
        audio = sample.audio_float if self.use_float_audio else sample.audio
        frame_len = max(1, int(round(sr * self.frame_ms / 1000.0)))
        hop_len = max(1, int(round(sr * (self.hop_ms or self.frame_ms) / 1000.0)))

        frames: list[np.ndarray] = []
        for start in range(0, len(audio) - frame_len + 1, hop_len):
            chunk = audio[start : start + frame_len]
            vec = np.asarray(self.frame_fn(chunk, sr), dtype=np.float32).reshape(-1)
            frames.append(vec)

        if not frames:
            return np.empty((0, 0), dtype=np.float32)
        return np.stack(frames, axis=0)


@dataclass
class FixedImuSequenceTransform:
    """Resample selected IMU channels to a fixed ``(target_len, C)`` float32 tensor."""

    channels: Sequence[str] = ("ax", "ay", "az", "gx", "gy", "gz")
    target_len: int = 120
    remove_accel_baseline: bool = True

    def __call__(self, sample: WindowSample) -> np.ndarray:
        return sample.imu_matrix(
            channels=self.channels,
            target_len=self.target_len,
            remove_accel_baseline=self.remove_accel_baseline,
        )

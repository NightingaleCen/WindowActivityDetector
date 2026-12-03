"""Save, load, list, and delete synchronized audio + IMU recordings."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any, Sequence
import wave

import numpy as np

from host.data.labels import LabelInterval, LabelStatus, load_labels


@dataclass
class Recording:
    """Loaded recording directory containing audio, IMU, chunks, events, labels, and metadata."""

    path: Path
    meta: dict[str, Any]
    audio_sample_rate: int
    audio: np.ndarray  # int16, shape (N,)
    imu: dict[str, np.ndarray]  # keys: t, timestamp_us, ax, ay, az, gx, gy, gz
    audio_chunks: dict[str, np.ndarray]  # keys: chunk_idx, t, timestamp_us, num_samples
    events: list[dict[str, Any]]
    labels: list[LabelInterval] = field(default_factory=list)
    label_status: LabelStatus = "unlabeled"

    @property
    def audio_wav_path(self) -> Path:
        return self.path / "audio.wav"

    @property
    def audio_float(self) -> np.ndarray:
        """Audio normalized to [-1.0, 1.0] as float32."""
        return self.audio.astype(np.float32) / 32768.0

    @property
    def audio_time_s(self) -> np.ndarray:
        """Sample-index time axis in seconds for audio."""
        return np.arange(len(self.audio), dtype=np.float64) / float(self.audio_sample_rate)

    @property
    def accel_magnitude(self) -> np.ndarray:
        """Euclidean norm of 3-axis acceleration in g."""
        return np.sqrt(
            self.imu["ax"] ** 2 + self.imu["ay"] ** 2 + self.imu["az"] ** 2
        )

    @property
    def dynamic_accel_magnitude(self) -> np.ndarray:
        """Median-baseline-removed 3D dynamic acceleration magnitude in g."""
        ax = self.imu["ax"]
        ay = self.imu["ay"]
        az = self.imu["az"]
        if len(ax) == 0:
            return np.empty(0, dtype=np.float32)
        dax = ax - float(np.median(ax))
        day = ay - float(np.median(ay))
        daz = az - float(np.median(az))
        return np.sqrt(dax ** 2 + day ** 2 + daz ** 2)


def save_recording(
    output_dir: str | Path,
    *,
    audio_samples: np.ndarray,
    audio_sample_rate: int,
    imu_rows: Sequence[tuple[int, float, float, float, float, float, float]],
    audio_chunk_rows: Sequence[tuple[int, int, int]],
    meta: dict[str, Any],
    events: Sequence[dict[str, Any]] = (),
) -> Path:
    """Write a recording folder with audio.wav, imu.csv, audio_chunks.csv, and meta.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pcm = np.ascontiguousarray(audio_samples, dtype="<i2")
    with wave.open(str(out / "audio.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(audio_sample_rate))
        wf.writeframes(pcm.tobytes())

    with (out / "imu.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["timestamp_s", "timestamp_us", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]
        )
        for ts_us, ax, ay, az, gx, gy, gz in imu_rows:
            writer.writerow(
                [
                    f"{ts_us / 1e6:.6f}",
                    ts_us,
                    f"{ax:.6f}",
                    f"{ay:.6f}",
                    f"{az:.6f}",
                    f"{gx:.6f}",
                    f"{gy:.6f}",
                    f"{gz:.6f}",
                ]
            )

    with (out / "audio_chunks.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["chunk_idx", "timestamp_s", "timestamp_us", "num_samples"])
        for chunk_idx, ts_us, num_samples in audio_chunk_rows:
            writer.writerow([chunk_idx, f"{ts_us / 1e6:.6f}", ts_us, num_samples])

    if events:
        with (out / "events.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["host_elapsed_s", "marker"])
            for ev in events:
                writer.writerow([f"{ev['host_elapsed_s']:.6f}", ev["marker"]])

    with (out / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return out


def load_recording(recording_dir: str | Path) -> Recording:
    """Load a saved recording folder into numpy arrays and metadata."""
    rec_path = Path(recording_dir)

    with (rec_path / "meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)

    with wave.open(str(rec_path / "audio.wav"), "rb") as wf:
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").copy()

    t_list: list[float] = []
    ts_us_list: list[int] = []
    ax_list: list[float] = []
    ay_list: list[float] = []
    az_list: list[float] = []
    gx_list: list[float] = []
    gy_list: list[float] = []
    gz_list: list[float] = []

    with (rec_path / "imu.csv").open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_list.append(float(row["timestamp_s"]))
            ts_us_list.append(int(row["timestamp_us"]))
            ax_list.append(float(row["ax_g"]))
            ay_list.append(float(row["ay_g"]))
            az_list.append(float(row["az_g"]))
            gx_list.append(float(row["gx_dps"]))
            gy_list.append(float(row["gy_dps"]))
            gz_list.append(float(row["gz_dps"]))

    imu = {
        "t": np.asarray(t_list, dtype=np.float64),
        "timestamp_us": np.asarray(ts_us_list, dtype=np.int64),
        "ax": np.asarray(ax_list, dtype=np.float32),
        "ay": np.asarray(ay_list, dtype=np.float32),
        "az": np.asarray(az_list, dtype=np.float32),
        "gx": np.asarray(gx_list, dtype=np.float32),
        "gy": np.asarray(gy_list, dtype=np.float32),
        "gz": np.asarray(gz_list, dtype=np.float32),
    }

    chunk_idx_list: list[int] = []
    chunk_t_list: list[float] = []
    chunk_ts_us_list: list[int] = []
    chunk_n_list: list[int] = []

    chunks_path = rec_path / "audio_chunks.csv"
    if chunks_path.exists():
        with chunks_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                chunk_idx_list.append(int(row["chunk_idx"]))
                chunk_t_list.append(float(row["timestamp_s"]))
                chunk_ts_us_list.append(int(row["timestamp_us"]))
                chunk_n_list.append(int(row["num_samples"]))

    audio_chunks = {
        "chunk_idx": np.asarray(chunk_idx_list, dtype=np.int64),
        "t": np.asarray(chunk_t_list, dtype=np.float64),
        "timestamp_us": np.asarray(chunk_ts_us_list, dtype=np.int64),
        "num_samples": np.asarray(chunk_n_list, dtype=np.int64),
    }

    events: list[dict[str, Any]] = []
    events_path = rec_path / "events.csv"
    if events_path.exists():
        with events_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                events.append(
                    {
                        "host_elapsed_s": float(row["host_elapsed_s"]),
                        "marker": row["marker"],
                    }
                )

    label_status, labels = load_labels(rec_path)

    return Recording(
        path=rec_path,
        meta=meta,
        audio_sample_rate=sample_rate,
        audio=audio,
        imu=imu,
        audio_chunks=audio_chunks,
        events=events,
        labels=labels,
        label_status=label_status,
    )


def load_recording_meta(recording_dir: str | Path) -> dict[str, Any]:
    """Read only meta.json for fast directory listing."""
    with (Path(recording_dir) / "meta.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def list_recordings(root_dir: str | Path = "data/pilot") -> list[Path]:
    """Return recording folders sorted newest-first under root_dir."""
    root = Path(root_dir)
    if not root.exists():
        return []
    return sorted((p.parent for p in root.rglob("meta.json")), reverse=True)


def list_data_folders(data_root: str | Path = "data") -> list[str]:
    """Return sorted relative subfolder paths under data_root that contain recordings."""
    root = Path(data_root).resolve()
    if not root.exists():
        return []
    folders: set[str] = set()
    for meta_file in root.rglob("meta.json"):
        rec_dir = meta_file.parent.resolve()
        parent = rec_dir.parent
        if parent == root:
            folders.add(".")
        elif root in parent.parents:
            folders.add(parent.relative_to(root).as_posix())
    return sorted(folders)


def resolve_recording_path(
    rel_path: str, *, data_root: str | Path = "data"
) -> Path:
    """Safely resolve a recording path relative to data_root and verify meta.json exists."""
    root = Path(data_root).resolve()
    candidate = (root / rel_path).resolve()
    if root not in candidate.parents:
        raise ValueError(f"Path outside data root: {rel_path}")
    if not (candidate / "meta.json").exists():
        raise FileNotFoundError(f"Recording not found: {rel_path}")
    return candidate


def delete_recording(recording_dir: str | Path, *, allowed_root: str | Path = "data") -> bool:
    """Safely delete a recording directory containing meta.json inside allowed_root."""
    rec_path = Path(recording_dir).resolve()
    root_path = Path(allowed_root).resolve()

    if root_path not in rec_path.parents:
        raise ValueError(f"Refusing to delete path outside {root_path}: {rec_path}")
    if not (rec_path / "meta.json").exists():
        return False

    shutil.rmtree(rec_path)
    return True

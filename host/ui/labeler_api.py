"""FastAPI router powering the interactive Inspect & Label web view."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
import numpy as np
import plotly
from pydantic import BaseModel, Field
from scipy import signal

from host.data.io import (
    delete_recording,
    list_data_folders,
    list_recordings,
    load_recording,
    load_recording_meta,
    resolve_recording_path,
)
from host.data.labels import (
    LABEL_CLASSES,
    LABEL_COLORS,
    LabelInterval,
    clear_labels,
    load_labels,
    save_labels,
    summarize_labels,
)
from host.data.plotting import _downsample_audio_envelope

STATIC_DIR = Path(__file__).resolve().parent / "static"
PLOTLY_JS_PATH = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"


class LabelIntervalPayload(BaseModel):
    start_s: float
    end_s: float
    label: str
    note: str = ""


class SaveLabelsRequest(BaseModel):
    path: str
    intervals: list[LabelIntervalPayload] = Field(default_factory=list)


class DeleteRecordingsRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)


def _round_list(arr: np.ndarray, decimals: int = 4) -> list[float]:
    if len(arr) == 0:
        return []
    return np.round(arr.astype(np.float64), decimals).tolist()


def _compute_audio_rms(
    audio_f: np.ndarray, sample_rate: int, win_ms: float = 50.0, hop_ms: float = 20.0
) -> tuple[list[float], list[float]]:
    """Compute DC-removed windowed audio RMS envelope."""
    n = len(audio_f)
    if n == 0 or sample_rate <= 0:
        return [], []
    win = max(1, int(round(sample_rate * win_ms / 1000.0)))
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    if n < win:
        rms = float(np.sqrt(np.mean((audio_f - float(np.mean(audio_f))) ** 2)))
        return [round(n / (2.0 * sample_rate), 4)], [round(rms, 5)]

    x = audio_f - float(np.mean(audio_f))
    n_frames = 1 + (n - win) // hop
    # Use cumulative sum of squares for fast O(N) windowed RMS
    sq = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))
    starts = np.arange(n_frames) * hop
    ends = starts + win
    means = (sq[ends] - sq[starts]) / float(win)
    rms = np.sqrt(np.maximum(means, 0.0))
    times = (starts + win / 2.0) / float(sample_rate)
    return _round_list(times, 4), _round_list(rms, 5)


def _compute_spectrogram_payload(
    audio_f: np.ndarray, sample_rate: int, max_time_bins: int = 500
) -> dict[str, Any] | None:
    """Compute compact dB spectrogram payload suitable for fast browser transfer."""
    if len(audio_f) < 256 or sample_rate <= 0:
        return None
    nperseg = min(256, len(audio_f))
    noverlap = int(nperseg * 0.75)
    freqs, times, sxx = signal.spectrogram(
        audio_f,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
        mode="psd",
    )
    if sxx.size == 0:
        return None

    # Downsample time bins if recording is long so JSON stays snappy
    if len(times) > max_time_bins:
        step = max(1, int(np.ceil(len(times) / max_time_bins)))
        times = times[::step]
        sxx = sxx[:, ::step]

    sxx_db = 10.0 * np.log10(np.maximum(sxx, 1e-12))
    vmax = float(np.max(sxx_db))
    vmin = vmax - 60.0

    return {
        "t": _round_list(times, 3),
        "f_khz": _round_list(freqs / 1000.0, 3),
        "z_db": np.round(sxx_db, 1).tolist(),
        "zmin": round(vmin, 1),
        "zmax": round(vmax, 1),
    }


def _recording_duration_s(meta: dict[str, Any], rec_audio_s: float | None = None) -> float:
    dur = meta.get("duration", {})
    for key in ("board_s", "audio_s", "host_s"):
        val = dur.get(key)
        if val is not None and float(val) > 0:
            return float(val)
    if rec_audio_s is not None and rec_audio_s > 0:
        return float(rec_audio_s)
    return 0.0


def create_labeler_router(data_root: Path) -> APIRouter:
    """Create the FastAPI router bound to the project's data directory."""
    router = APIRouter()
    resolved_root = data_root.resolve()

    @router.get("/labeler", response_class=HTMLResponse)
    def serve_labeler_page() -> HTMLResponse:
        html_path = STATIC_DIR / "labeler.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="labeler.html not found")
        return HTMLResponse(
            content=html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/labeler/plotly.min.js")
    def serve_plotly_js() -> FileResponse:
        if not PLOTLY_JS_PATH.exists():
            raise HTTPException(status_code=404, detail="Bundled plotly.min.js not found")
        return FileResponse(
            path=PLOTLY_JS_PATH,
            media_type="application/javascript",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @router.get("/api/labeler/config")
    def get_config() -> dict[str, Any]:
        return {
            "classes": list(LABEL_CLASSES),
            "colors": LABEL_COLORS,
            "data_root": str(resolved_root),
        }

    @router.get("/api/labeler/recordings")
    def get_recordings(
        folder: str = Query(default="All"),
        window: str = Query(default="All"),
        session: str = Query(default="All"),
        status: str = Query(default="All"),
        search: str = Query(default=""),
    ) -> dict[str, Any]:
        folders = list_data_folders(resolved_root)

        if folder and folder != "All":
            scan_dir = (resolved_root / folder).resolve()
            if scan_dir != resolved_root and resolved_root not in scan_dir.parents:
                raise HTTPException(status_code=400, detail="Invalid folder path")
        else:
            scan_dir = resolved_root

        rec_paths = list_recordings(scan_dir)
        all_windows: set[str] = set()
        all_sessions: set[str] = set()
        items: list[dict[str, Any]] = []

        # Aggregate stats across currently filtered items
        filtered_class_counts: Counter[str] = Counter()
        stat_labeled = 0
        stat_bg_only = 0
        stat_unlabeled = 0

        search_lower = search.strip().lower()

        for p in rec_paths:
            try:
                meta = load_recording_meta(p)
            except Exception:
                continue

            p_resolved = p.resolve()
            rel_path = p_resolved.relative_to(resolved_root).as_posix()
            parent = p_resolved.parent
            rec_folder = (
                "." if parent == resolved_root else parent.relative_to(resolved_root).as_posix()
            )

            win = str(meta.get("window_id", "") or "")
            sess = str(meta.get("session_id", "") or "")
            if win:
                all_windows.add(win)
            if sess:
                all_sessions.add(sess)

            lbl_status, intervals = load_labels(p_resolved)
            lbl_info = summarize_labels(lbl_status, intervals)

            if window and window != "All" and win != window:
                continue
            if session and session != "All" and sess != session:
                continue
            if status and status != "All" and lbl_status != status:
                continue

            rec_id = str(meta.get("recording_id", p.name))
            desc = str(meta.get("description") or meta.get("label") or "")

            if search_lower:
                haystack = f"{rec_id} {desc} {win} {sess} {rec_folder} {lbl_info['summary']}".lower()
                if search_lower not in haystack:
                    continue

            integ = meta.get("integrity", {})
            issues = (
                not integ.get("received_stop_ack", False)
                or integ.get("seq_gaps", 0) > 0
                or integ.get("crc_errors", 0) > 0
                or integ.get("board_dropped_audio_chunks", 0) > 0
            )
            counts = meta.get("counts", {})
            dur_s = _recording_duration_s(meta)

            if lbl_status == "labeled":
                stat_labeled += 1
            elif lbl_status == "background_only":
                stat_bg_only += 1
            else:
                stat_unlabeled += 1
            for k, v in lbl_info["counts"].items():
                filtered_class_counts[k] += v

            items.append(
                {
                    "rel_path": rel_path,
                    "folder": rec_folder,
                    "recording_id": rec_id,
                    "description": desc,
                    "window_id": win,
                    "session_id": sess,
                    "duration_s": round(dur_s, 2),
                    "audio_hz": round(float(counts.get("effective_audio_hz", 0.0)), 0),
                    "imu_hz": round(float(counts.get("effective_imu_hz", 0.0)), 1),
                    "integrity_ok": not issues,
                    "label_status": lbl_status,
                    "label_summary": lbl_info["summary"],
                    "label_count": lbl_info["count"],
                    "label_counts": lbl_info["counts"],
                }
            )

        return {
            "folders": folders,
            "windows": sorted(all_windows),
            "sessions": sorted(all_sessions),
            "stats": {
                "total": len(items),
                "labeled": stat_labeled,
                "background_only": stat_bg_only,
                "unlabeled": stat_unlabeled,
                "class_counts": {
                    cls: filtered_class_counts.get(cls, 0) for cls in LABEL_CLASSES
                },
            },
            "recordings": items,
        }

    @router.get("/api/labeler/recording")
    def get_recording_detail(
        path: str = Query(...),
        include_spectrogram: bool = Query(default=True),
    ) -> dict[str, Any]:
        try:
            rec_path = resolve_recording_path(path, data_root=resolved_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        rec = load_recording(rec_path)
        audio_f = rec.audio_float
        audio_t = rec.audio_time_s
        audio_s = len(audio_f) / float(rec.audio_sample_rate) if rec.audio_sample_rate > 0 else 0.0
        duration_s = _recording_duration_s(rec.meta, rec_audio_s=audio_s)
        if len(rec.imu["t"]) > 0:
            duration_s = max(duration_s, float(rec.imu["t"][-1]))
        duration_s = max(duration_s, audio_s)

        t_ds, y_ds = _downsample_audio_envelope(audio_t, audio_f, max_bins=2400)
        rms_t, rms_y = _compute_audio_rms(audio_f, rec.audio_sample_rate)
        spec = (
            _compute_spectrogram_payload(audio_f, rec.audio_sample_rate)
            if include_spectrogram
            else None
        )

        rel_path = rec_path.relative_to(resolved_root).as_posix()
        parent = rec_path.parent
        rec_folder = (
            "." if parent == resolved_root else parent.relative_to(resolved_root).as_posix()
        )
        lbl_info = summarize_labels(rec.label_status, rec.labels)

        return {
            "rel_path": rel_path,
            "folder": rec_folder,
            "duration_s": round(duration_s, 4),
            "meta": rec.meta,
            "events": rec.events,
            "label_status": rec.label_status,
            "label_summary": lbl_info["summary"],
            "labels": [iv.to_dict() for iv in rec.labels],
            "audio_url": f"/api/labeler/audio?path={quote(rel_path, safe='')}",
            "imu": {
                "t": _round_list(rec.imu["t"], 4),
                "ax": _round_list(rec.imu["ax"], 4),
                "ay": _round_list(rec.imu["ay"], 4),
                "az": _round_list(rec.imu["az"], 4),
                "mag": _round_list(rec.accel_magnitude, 4),
                "dyn_mag": _round_list(rec.dynamic_accel_magnitude, 4),
                "gx": _round_list(rec.imu["gx"], 3),
                "gy": _round_list(rec.imu["gy"], 3),
                "gz": _round_list(rec.imu["gz"], 3),
            },
            "audio": {
                "sample_rate": rec.audio_sample_rate,
                "t": _round_list(t_ds, 4),
                "y": _round_list(y_ds, 4),
                "rms_t": rms_t,
                "rms_y": rms_y,
            },
            "spectrogram": spec,
        }

    @router.get("/api/labeler/audio")
    def get_recording_audio(path: str = Query(...)) -> FileResponse:
        try:
            rec_path = resolve_recording_path(path, data_root=resolved_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        wav_path = rec_path / "audio.wav"
        if not wav_path.exists():
            raise HTTPException(status_code=404, detail="audio.wav not found")
        return FileResponse(path=wav_path, media_type="audio/wav")

    @router.put("/api/labeler/labels")
    def put_labels(req: SaveLabelsRequest) -> dict[str, Any]:
        try:
            rec_path = resolve_recording_path(req.path, data_root=resolved_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        meta = load_recording_meta(rec_path)
        duration_s = _recording_duration_s(meta)
        intervals = [
            LabelInterval(
                start_s=item.start_s,
                end_s=item.end_s,
                label=item.label,
                note=item.note,
            )
            for item in req.intervals
        ]

        try:
            new_status, cleaned, warnings = save_labels(
                rec_path,
                intervals,
                duration_s=duration_s if duration_s > 0 else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        info = summarize_labels(new_status, cleaned)
        return {
            "status": new_status,
            "labels": [iv.to_dict() for iv in cleaned],
            "summary": info["summary"],
            "counts": info["counts"],
            "warnings": warnings,
        }

    @router.delete("/api/labeler/labels")
    def reset_labels(path: str = Query(...)) -> dict[str, Any]:
        try:
            rec_path = resolve_recording_path(path, data_root=resolved_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        clear_labels(rec_path)
        return {
            "status": "unlabeled",
            "labels": [],
            "summary": "unlabeled",
            "counts": {},
        }

    @router.post("/api/labeler/recordings/delete")
    def delete_recordings_batch(req: DeleteRecordingsRequest) -> dict[str, Any]:
        deleted: list[str] = []
        failed: list[dict[str, str]] = []

        for rel in req.paths:
            try:
                rec_path = resolve_recording_path(rel, data_root=resolved_root)
                ok = delete_recording(rec_path, allowed_root=resolved_root)
                if ok:
                    deleted.append(rel)
                else:
                    failed.append({"path": rel, "error": "Not a valid recording"})
            except Exception as exc:
                failed.append({"path": rel, "error": str(exc)})

        return {"deleted": deleted, "failed": failed}

    return router

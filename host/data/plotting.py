"""Reusable Plotly figures for inspecting synchronized audio + IMU recordings.

Zero UI framework dependencies so the same charts can be imported directly in
Jupyter notebooks (`from host.data.plotting import build_recording_figure`).
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal

from host.data.io import Recording
from host.data.labels import LABEL_COLORS


def _downsample_audio_envelope(
    t: np.ndarray, y: np.ndarray, max_bins: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve transient peaks while keeping large waveforms fast in the browser."""
    n = len(y)
    if n == 0 or n <= max_bins * 2:
        return t, y

    bin_size = n // max_bins
    usable = bin_size * max_bins
    y_bins = y[:usable].reshape(max_bins, bin_size)
    t_bins = t[:usable].reshape(max_bins, bin_size)

    y_min = y_bins.min(axis=1)
    y_max = y_bins.max(axis=1)
    t_mid = t_bins[:, bin_size // 2]

    t_out = np.empty(max_bins * 2, dtype=np.float64)
    y_out = np.empty(max_bins * 2, dtype=np.float32)
    t_out[0::2] = t_mid
    t_out[1::2] = t_mid
    y_out[0::2] = y_min
    y_out[1::2] = y_max
    return t_out, y_out


def build_empty_figure(
    message: str = "Record a take or select a saved recording to view synchronized sensor waveforms.No recording loaded",
) -> go.Figure:
    """Minimal placeholder figure shown before any recording is loaded."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#94a3b8"),
    )
    fig.update_layout(
        template="plotly_white",
        height=360,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=16, r=16, t=16, b=16),
    )
    return fig


def build_recording_figure(
    rec: Recording,
    *,
    show_accel_mag: bool = True,
    show_spectrogram: bool = True,
) -> go.Figure:
    """Build a synchronized multi-panel Plotly chart for IMU + Audio + Spectrogram."""
    rows = 4 if show_spectrogram else 3
    row_heights = [0.24, 0.22, 0.24, 0.30] if show_spectrogram else [0.34, 0.32, 0.34]
    titles = [
        "Accelerometer (g)",
        "Gyroscope (deg/s)",
        "Audio Waveform",
    ]
    if show_spectrogram:
        titles.append("Spectrogram (dB)")

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        row_heights=row_heights,
        subplot_titles=titles,
    )

    imu_t = rec.imu["t"]
    if len(imu_t) > 0:
        fig.add_trace(
            go.Scatter(x=imu_t, y=rec.imu["ax"], name="ax", line=dict(color="#ef4444", width=1.3)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=imu_t, y=rec.imu["ay"], name="ay", line=dict(color="#10b981", width=1.3)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=imu_t, y=rec.imu["az"], name="az", line=dict(color="#3b82f6", width=1.3)),
            row=1,
            col=1,
        )
        if show_accel_mag:
            fig.add_trace(
                go.Scatter(
                    x=imu_t,
                    y=rec.accel_magnitude,
                    name="|a|",
                    line=dict(color="#334155", width=1.2, dash="dot"),
                ),
                row=1,
                col=1,
            )

        fig.add_trace(
            go.Scatter(x=imu_t, y=rec.imu["gx"], name="gx", line=dict(color="#f97316", width=1.3)),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=imu_t, y=rec.imu["gy"], name="gy", line=dict(color="#14b8a6", width=1.3)),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=imu_t, y=rec.imu["gz"], name="gz", line=dict(color="#8b5cf6", width=1.3)),
            row=2,
            col=1,
        )

    audio_f = rec.audio_float
    audio_t = rec.audio_time_s
    if len(audio_f) > 0:
        t_ds, y_ds = _downsample_audio_envelope(audio_t, audio_f, max_bins=2000)
        fig.add_trace(
            go.Scatter(
                x=t_ds,
                y=y_ds,
                name="audio",
                line=dict(color="#0284c7", width=1.0),
                showlegend=False,
            ),
            row=3,
            col=1,
        )

        if show_spectrogram and len(audio_f) >= 256:
            nperseg = min(256, len(audio_f))
            noverlap = int(nperseg * 0.75)
            freqs, times, sxx = signal.spectrogram(
                audio_f,
                fs=rec.audio_sample_rate,
                window="hann",
                nperseg=nperseg,
                noverlap=noverlap,
                scaling="density",
                mode="psd",
            )
            sxx_db = 10.0 * np.log10(np.maximum(sxx, 1e-12))
            vmax = float(np.max(sxx_db))
            vmin = vmax - 60.0

            fig.add_trace(
                go.Heatmap(
                    x=times,
                    y=freqs / 1000.0,
                    z=sxx_db,
                    zmin=vmin,
                    zmax=vmax,
                    colorscale="Viridis",
                    colorbar=dict(title="dB", len=0.25, y=0.13, thickness=10),
                    showscale=True,
                    name="spectrogram",
                ),
                row=4,
                col=1,
            )
            fig.update_yaxes(title_text="kHz", row=4, col=1)

    for ev in rec.events:
        t_ev = float(ev["host_elapsed_s"])
        marker = str(ev["marker"])
        for r in range(1, rows + 1):
            fig.add_vline(
                x=t_ev,
                line_width=1.1,
                line_dash="dash",
                line_color="#dc2626",
                row=r,
                col=1,
            )
        fig.add_annotation(
            x=t_ev,
            y=1.02,
            xref="x",
            yref="paper",
            text=marker,
            showarrow=False,
            font=dict(size=10, color="#b91c1c"),
        )

    for iv in rec.labels:
        style = LABEL_COLORS.get(
            iv.label,
            {"line": "#64748b", "fill": "rgba(100, 116, 139, 0.2)"},
        )
        for r in range(1, rows + 1):
            fig.add_vrect(
                x0=iv.start_s,
                x1=iv.end_s,
                fillcolor=style["fill"],
                line_width=1.2,
                line_color=style["line"],
                layer="above",
                row=r,
                col=1,
            )
        fig.add_annotation(
            x=(iv.start_s + iv.end_s) / 2.0,
            y=1.01,
            xref="x",
            yref="paper",
            text=iv.label,
            showarrow=False,
            font=dict(size=10, color=style["line"]),
        )

    desc = rec.meta.get("description") or rec.meta.get("label") or rec.path.name
    win = rec.meta.get("window_id", "")
    sess = rec.meta.get("session_id", "")
    ctx = " / ".join(p for p in (win, sess) if p)
    title_text = f"<b>{desc}</b>" + (f"  ·  {ctx}" if ctx else "")

    fig.update_yaxes(title_text="g", row=1, col=1)
    fig.update_yaxes(title_text="deg/s", row=2, col=1)
    fig.update_yaxes(title_text="Amp", row=3, col=1)
    fig.update_xaxes(title_text="Time (s)", row=rows, col=1)

    fig.update_layout(
        template="plotly_white",
        title=dict(text=title_text, x=0.01, font=dict(size=14)),
        height=740 if show_spectrogram else 560,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=52, r=20, t=58, b=42),
    )
    return fig

"""Tab 1: Device connection, streaming capture, and latest recording preview."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import plotly.graph_objects as go

from host.capture.device import (
    RecorderManager,
    RecorderSnapshot,
    TakeConfig,
    detect_arduino_port,
    list_serial_ports,
)
from host.data.io import delete_recording, load_recording
from host.data.plotting import build_empty_figure, build_recording_figure


@dataclass
class CaptureTabRefs:
    out_dir: gr.Textbox


def _port_choices() -> tuple[list[tuple[str, str]], str | None]:
    options = list_serial_ports()
    choices = [(opt.display_name, opt.device) for opt in options]
    default = detect_arduino_port()
    if default is None and choices:
        default = choices[0][1]
    return choices, default


def _render_device_line(snap: RecorderSnapshot) -> str:
    if not snap.connected or snap.board_info is None:
        return (
            '<div class="wad-bar">'
            '<span class="wad-dot wad-dot-muted"></span>'
            '<span class="wad-muted">Disconnected</span>'
            '</div>'
        )
    info = snap.board_info
    return (
        '<div class="wad-bar">'
        '<span class="wad-dot wad-dot-ok"></span>'
        f'<span><strong>Connected</strong> · Nano 33 BLE Sense Rev{info.board_rev} · '
        f'{info.audio_sample_rate} Hz / {info.imu_accel_rate:.0f} Hz · '
        f'<code>{snap.port_name}</code></span>'
        '</div>'
    )


def _render_live_line(snap: RecorderSnapshot) -> str:
    if snap.last_error:
        return (
            '<div class="wad-bar wad-bar-err">'
            '<span class="wad-dot wad-dot-err"></span>'
            f'<span>{snap.last_error}</span>'
            '</div>'
        )

    if not snap.connected:
        return (
            '<div class="wad-bar">'
            '<span class="wad-dot wad-dot-muted"></span>'
            '<span class="wad-muted">Connect a board to start recording.</span>'
            '</div>'
        )

    if snap.state == "countdown":
        return (
            '<div class="wad-bar wad-bar-warn">'
            '<span class="wad-dot wad-dot-warn"></span>'
            f'<span><strong>Starting in {snap.countdown_remaining_s:.1f} s</strong></span>'
            '</div>'
        )

    if snap.state == "recording":
        dur_text = (
            f"{snap.elapsed_s:.1f} / {snap.target_duration_s:.1f} s"
            if snap.target_duration_s is not None
            else f"{snap.elapsed_s:.1f} s"
        )
        audio_hz = snap.audio_samples / snap.elapsed_s if snap.elapsed_s > 0.15 else 0.0
        imu_hz = snap.imu_samples / snap.elapsed_s if snap.elapsed_s > 0.15 else 0.0
        drops = snap.seq_gaps + snap.crc_errors + snap.overflow_packets
        drop_text = "0 drops" if drops == 0 else f"{drops} packet issues"
        return (
            '<div class="wad-bar wad-bar-rec">'
            '<span class="wad-dot wad-dot-rec"></span>'
            f'<span><strong>Recording</strong> · {dur_text} · '
            f'Audio {snap.audio_samples:,} ({audio_hz:,.0f} Hz) · '
            f'IMU {snap.imu_samples:,} ({imu_hz:.1f} Hz) · {drop_text}</span>'
            '</div>'
        )

    if snap.state == "saving":
        return (
            '<div class="wad-bar wad-bar-warn">'
            '<span class="wad-dot wad-dot-warn"></span>'
            '<span><strong>Saving…</strong></span>'
            '</div>'
        )

    return (
        '<div class="wad-bar">'
        '<span class="wad-dot wad-dot-ok"></span>'
        '<span class="wad-muted">Ready</span>'
        '</div>'
    )


def _render_preview(
    rec_path: Path | None,
    *,
    show_accel_mag: bool = True,
    show_spectrogram: bool = True,
) -> tuple[str, str | None, go.Figure, str]:
    if rec_path is None or not rec_path.exists():
        return (
            '<div class="wad-meta-line wad-muted">No recording yet.</div>',
            None,
            build_empty_figure(),
            "",
        )

    rec = load_recording(rec_path)
    meta = rec.meta
    integ = meta.get("integrity", {})
    counts = meta.get("counts", {})
    dur = meta.get("duration", {})

    issues = (
        not integ.get("received_stop_ack", False)
        or integ.get("seq_gaps", 0) > 0
        or integ.get("crc_errors", 0) > 0
        or integ.get("board_dropped_audio_chunks", 0) > 0
    )
    badge = (
        '<span class="wad-tag wad-tag-warn">WARN</span>'
        if issues
        else '<span class="wad-tag wad-tag-ok">OK</span>'
    )
    summary_html = (
        '<div class="wad-meta-line">'
        f'<code>{rec.path.name}</code> {badge} · '
        f'{dur.get("board_s", 0):.2f} s · '
        f'Audio {counts.get("effective_audio_hz", 0):.0f} Hz · '
        f'IMU {counts.get("effective_imu_hz", 0):.1f} Hz · '
        f'drops={integ.get("seq_gaps", 0) + integ.get("board_dropped_audio_chunks", 0)}'
        '</div>'
    )
    fig = build_recording_figure(
        rec,
        show_accel_mag=show_accel_mag,
        show_spectrogram=show_spectrogram,
    )
    wav = str(rec.audio_wav_path) if rec.audio_wav_path.exists() else None
    return summary_html, wav, fig, str(rec.path)


def build_capture_tab(manager: RecorderManager) -> CaptureTabRefs:
    """Build Tab 1 UI components and event bindings."""
    init_choices, init_port = _port_choices()
    init_snap = manager.get_snapshot()

    last_seen_take_seq = gr.State(init_snap.completed_take_seq)
    last_saved_path_state = gr.State("")
    poll_timer = gr.Timer(value=0.25, active=False)

    # 1. Device bar
    with gr.Row(equal_height=True):
        port_dropdown = gr.Dropdown(
            label="Port",
            choices=init_choices,
            value=init_port,
            allow_custom_value=True,
            scale=5,
            min_width=240,
            elem_id="wad-field-port",
        )
        refresh_ports_btn = gr.Button("Refresh", variant="secondary", scale=1, min_width=95)
        connect_btn = gr.Button("Connect", variant="primary", scale=1, min_width=95)
        disconnect_btn = gr.Button("Disconnect", variant="secondary", scale=1, min_width=95)

    conn_status_html = gr.HTML(_render_device_line(init_snap))

    gr.HTML('<hr class="wad-sep">')

    # 2. Balanced two-row capture strip
    with gr.Row(equal_height=True):
        desc_box = gr.Textbox(
            label="Description",
            value="",
            placeholder="e.g. gentle open, knock test, quiet",
            scale=4,
            min_width=220,
            elem_id="wad-field-description",
        )
        window_id_box = gr.Textbox(
            label="Window",
            value="win1",
            scale=1,
            min_width=110,
            elem_id="wad-field-window",
        )
        session_id_box = gr.Textbox(
            label="Session",
            value="s01",
            scale=1,
            min_width=110,
            elem_id="wad-field-session",
        )

    with gr.Row(equal_height=True):
        mode_dropdown = gr.Dropdown(
            label="Mode",
            choices=["Fixed", "Manual"],
            value="Fixed",
            scale=1,
            min_width=110,
            elem_id="wad-field-mode",
        )
        duration_num = gr.Number(
            label="Duration (s)",
            value=4.0,
            minimum=0.5,
            maximum=300.0,
            step=0.5,
            scale=1,
            min_width=110,
            elem_id="wad-field-duration",
        )
        delay_dropdown = gr.Dropdown(
            label="Delay (s)",
            choices=[0, 1, 2, 3],
            value=1,
            scale=1,
            min_width=100,
            elem_id="wad-field-delay",
        )
        start_btn = gr.Button("Start", variant="primary", scale=1, min_width=100)
        stop_btn = gr.Button("Stop", variant="stop", scale=1, min_width=100)

    live_line_html = gr.HTML(_render_live_line(init_snap))

    with gr.Accordion("Output Settings", open=False):
        out_dir_box = gr.Textbox(label="Output Directory", value="data/pilot")

    gr.HTML('<hr class="wad-sep">')

    # 3. Latest recording preview
    gr.HTML('<div class="wad-section-title">Preview</div>')

    with gr.Row(equal_height=True):
        preview_summary_html = gr.HTML(
            '<div class="wad-meta-line wad-muted">No recording yet.</div>',
        )
        preview_show_mag = gr.Checkbox(
            label="|a|",
            value=True,
            scale=0,
            elem_id="wad-field-mag-capture",
        )
        preview_show_spec = gr.Checkbox(
            label="Spectrogram",
            value=True,
            scale=0,
            elem_id="wad-field-spec-capture",
        )
        delete_last_btn = gr.Button("Delete", variant="secondary", size="sm", scale=0)

    preview_audio = gr.Audio(
        label="Audio",
        type="filepath",
        interactive=False,
        editable=False,
    )
    preview_plot = gr.Plot(value=build_empty_figure(), show_label=False)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def on_refresh_ports() -> Any:
        choices, default = _port_choices()
        return gr.Dropdown(choices=choices, value=default)

    def on_connect(port_name: str | None) -> tuple[str, str]:
        if not port_name:
            gr.Warning("Select a serial port first.")
            snap = manager.get_snapshot()
            return _render_device_line(snap), _render_live_line(snap)
        try:
            manager.connect(port_name)
        except Exception as exc:
            gr.Error(str(exc))
        snap = manager.get_snapshot()
        return _render_device_line(snap), _render_live_line(snap)

    def on_disconnect() -> tuple[str, str, Any]:
        manager.disconnect()
        snap = manager.get_snapshot()
        return _render_device_line(snap), _render_live_line(snap), gr.Timer(active=False)

    def on_mode_change(mode: str) -> Any:
        return gr.Number(interactive=(mode == "Fixed"))

    def on_start(
        out_dir: str,
        window_id: str,
        session_id: str,
        description: str,
        mode: str,
        duration_val: float | None,
        delay_val: int,
    ) -> tuple[str, Any]:
        dur = float(duration_val) if (mode == "Fixed" and duration_val) else None
        cfg = TakeConfig(
            out_dir=out_dir or "data/pilot",
            window_id=window_id or "win1",
            session_id=session_id or "s01",
            description=description or "",
            duration_s=dur,
            countdown_s=int(delay_val or 0),
        )
        try:
            manager.start_recording(cfg)
        except Exception as exc:
            gr.Warning(str(exc))
            return _render_live_line(manager.get_snapshot()), gr.Timer(active=False)

        return _render_live_line(manager.get_snapshot()), gr.Timer(active=True)

    def on_stop(
        seen_seq: int, show_mag: bool, show_spec: bool
    ) -> tuple[str, Any, int, Any, Any, Any, Any]:
        manager.stop_recording(wait=True)
        snap = manager.get_snapshot()
        if snap.completed_take_seq != seen_seq and snap.last_saved_path is not None:
            summary, wav, fig, path_str = _render_preview(
                snap.last_saved_path,
                show_accel_mag=show_mag,
                show_spectrogram=show_spec,
            )
            return (
                _render_live_line(snap),
                gr.Timer(active=False),
                snap.completed_take_seq,
                summary,
                wav,
                fig,
                path_str,
            )
        return (
            _render_live_line(snap),
            gr.Timer(active=False),
            seen_seq,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )

    def on_poll(
        seen_seq: int, show_mag: bool, show_spec: bool
    ) -> tuple[str, Any, int, Any, Any, Any, Any]:
        snap = manager.get_snapshot()
        line = _render_live_line(snap)

        if snap.state in {"countdown", "recording", "saving"}:
            return line, gr.Timer(active=True), seen_seq, gr.skip(), gr.skip(), gr.skip(), gr.skip()

        if snap.completed_take_seq != seen_seq and snap.last_saved_path is not None:
            summary, wav, fig, path_str = _render_preview(
                snap.last_saved_path,
                show_accel_mag=show_mag,
                show_spectrogram=show_spec,
            )
            return line, gr.Timer(active=False), snap.completed_take_seq, summary, wav, fig, path_str

        return line, gr.Timer(active=False), seen_seq, gr.skip(), gr.skip(), gr.skip(), gr.skip()

    def on_redraw(
        path_str: str, show_mag: bool, show_spec: bool
    ) -> tuple[str, str | None, go.Figure, str]:
        p = Path(path_str) if path_str else None
        return _render_preview(p, show_accel_mag=show_mag, show_spectrogram=show_spec)

    def on_delete_last(path_str: str) -> tuple[str, str | None, go.Figure, str]:
        if not path_str:
            gr.Warning("No recording to delete.")
            return _render_preview(None)
        try:
            deleted = delete_recording(path_str, allowed_root="data")
            if deleted:
                gr.Info(f"Deleted {Path(path_str).name}")
        except Exception as exc:
            gr.Error(str(exc))
            return gr.skip(), gr.skip(), gr.skip(), path_str
        return _render_preview(None)

    refresh_ports_btn.click(on_refresh_ports, outputs=[port_dropdown])
    connect_btn.click(on_connect, inputs=[port_dropdown], outputs=[conn_status_html, live_line_html])
    disconnect_btn.click(
        on_disconnect, outputs=[conn_status_html, live_line_html, poll_timer]
    )
    mode_dropdown.change(on_mode_change, inputs=[mode_dropdown], outputs=[duration_num])

    start_btn.click(
        on_start,
        inputs=[
            out_dir_box,
            window_id_box,
            session_id_box,
            desc_box,
            mode_dropdown,
            duration_num,
            delay_dropdown,
        ],
        outputs=[live_line_html, poll_timer],
    )
    stop_btn.click(
        on_stop,
        inputs=[last_seen_take_seq, preview_show_mag, preview_show_spec],
        outputs=[
            live_line_html,
            poll_timer,
            last_seen_take_seq,
            preview_summary_html,
            preview_audio,
            preview_plot,
            last_saved_path_state,
        ],
    )
    poll_timer.tick(
        on_poll,
        inputs=[last_seen_take_seq, preview_show_mag, preview_show_spec],
        outputs=[
            live_line_html,
            poll_timer,
            last_seen_take_seq,
            preview_summary_html,
            preview_audio,
            preview_plot,
            last_saved_path_state,
        ],
    )

    preview_show_mag.change(
        on_redraw,
        inputs=[last_saved_path_state, preview_show_mag, preview_show_spec],
        outputs=[preview_summary_html, preview_audio, preview_plot, last_saved_path_state],
    )
    preview_show_spec.change(
        on_redraw,
        inputs=[last_saved_path_state, preview_show_mag, preview_show_spec],
        outputs=[preview_summary_html, preview_audio, preview_plot, last_saved_path_state],
    )
    delete_last_btn.click(
        on_delete_last,
        inputs=[last_saved_path_state],
        outputs=[preview_summary_html, preview_audio, preview_plot, last_saved_path_state],
    )

    return CaptureTabRefs(out_dir=out_dir_box)

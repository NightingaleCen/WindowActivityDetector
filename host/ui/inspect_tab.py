"""Tab 2: Browse, filter, inspect, and manage saved recordings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import gradio as gr
import plotly.graph_objects as go

from host.data.io import (
    delete_recording,
    list_recordings,
    load_recording,
    load_recording_meta,
)
from host.data.plotting import build_empty_figure, build_recording_figure

TABLE_HEADERS = [
    "ID",
    "Description",
    "Window",
    "Session",
    "Duration (s)",
    "Audio Hz",
    "IMU Hz",
    "Status",
]


@dataclass
class InspectTabRefs:
    on_refresh: Callable[..., Any]
    filter_inputs: list[Any]
    filter_outputs: list[Any]


def _get_description(meta: dict[str, Any]) -> str:
    return str(meta.get("description") or meta.get("label") or "")


def _scan_table(
    root_dir: str,
    window_filter: str,
    session_filter: str,
) -> tuple[list[list[Any]], list[str], list[str], list[str]]:
    paths = list_recordings(root_dir or "data/pilot")
    records: list[tuple[Path, dict[str, Any]]] = []
    windows: set[str] = set()
    sessions: set[str] = set()

    for p in paths:
        try:
            meta = load_recording_meta(p)
        except Exception:
            continue
        records.append((p, meta))
        if meta.get("window_id"):
            windows.add(str(meta["window_id"]))
        if meta.get("session_id"):
            sessions.add(str(meta["session_id"]))

    rows: list[list[Any]] = []
    filtered_paths: list[str] = []

    for p, meta in records:
        win = str(meta.get("window_id", ""))
        sess = str(meta.get("session_id", ""))

        if window_filter and window_filter != "All" and win != window_filter:
            continue
        if session_filter and session_filter != "All" and sess != session_filter:
            continue

        dur = meta.get("duration", {}).get("board_s", 0.0)
        counts = meta.get("counts", {})
        integ = meta.get("integrity", {})
        issues = (
            not integ.get("received_stop_ack", False)
            or integ.get("seq_gaps", 0) > 0
            or integ.get("crc_errors", 0) > 0
            or integ.get("board_dropped_audio_chunks", 0) > 0
        )

        rows.append(
            [
                meta.get("recording_id", p.name),
                _get_description(meta),
                win,
                sess,
                round(float(dur), 2),
                round(float(counts.get("effective_audio_hz", 0.0)), 0),
                round(float(counts.get("effective_imu_hz", 0.0)), 1),
                "WARN" if issues else "OK",
            ]
        )
        filtered_paths.append(str(p))

    return (
        rows,
        filtered_paths,
        ["All", *sorted(windows)],
        ["All", *sorted(sessions)],
    )


def _render_selected(
    path_str: str | None,
    *,
    show_mag: bool = True,
    show_spec: bool = True,
) -> tuple[str, str | None, go.Figure, dict[str, Any]]:
    if not path_str or not Path(path_str).exists():
        return (
            '<div class="wad-meta-line wad-muted">Select a row above to inspect.</div>',
            None,
            build_empty_figure(),
            {},
        )

    rec = load_recording(path_str)
    meta = rec.meta
    dur = meta.get("duration", {})
    counts = meta.get("counts", {})
    integ = meta.get("integrity", {})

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
    desc = _get_description(meta)
    desc_part = f"<strong>{desc}</strong> · " if desc else ""

    header_html = (
        '<div class="wad-meta-line">'
        f'{desc_part}<code>{rec.path.name}</code> {badge} · '
        f'{dur.get("board_s", 0):.2f} s · '
        f'Audio {counts.get("effective_audio_hz", 0):.0f} Hz · '
        f'IMU {counts.get("effective_imu_hz", 0):.1f} Hz'
        '</div>'
    )
    fig = build_recording_figure(
        rec,
        show_accel_mag=show_mag,
        show_spectrogram=show_spec,
    )
    wav = str(rec.audio_wav_path) if rec.audio_wav_path.exists() else None
    return header_html, wav, fig, meta


def build_inspect_tab() -> InspectTabRefs:
    """Build Tab 2 UI components and event bindings."""
    init_rows, init_paths, init_wins, init_sess = _scan_table("data/pilot", "All", "All")

    row_paths_state = gr.State(init_paths)
    selected_path_state = gr.State(init_paths[0] if init_paths else "")

    with gr.Row(equal_height=True):
        root_dir_box = gr.Textbox(label="Directory", value="data/pilot", scale=2)
        win_filter = gr.Dropdown(label="Window", choices=init_wins, value="All", scale=1)
        sess_filter = gr.Dropdown(label="Session", choices=init_sess, value="All", scale=1)
        refresh_btn = gr.Button("Refresh", variant="secondary", scale=1)

    table = gr.Dataframe(
        value=init_rows,
        headers=TABLE_HEADERS,
        interactive=False,
        max_height=240,
        show_search="filter",
        wrap=False,
        show_label=False,
    )

    gr.HTML('<hr class="wad-sep">')
    gr.HTML('<div class="wad-section-title">Preview</div>')

    init_detail_html, init_wav, init_fig, init_meta = _render_selected(
        init_paths[0] if init_paths else None
    )

    with gr.Row(equal_height=True):
        detail_header_html = gr.HTML(init_detail_html)
        show_mag_cb = gr.Checkbox(
            label="|a|",
            value=True,
            scale=0,
            elem_id="wad-field-mag-inspect",
        )
        show_spec_cb = gr.Checkbox(
            label="Spectrogram",
            value=True,
            scale=0,
            elem_id="wad-field-spec-inspect",
        )
        delete_btn = gr.Button("Delete", variant="secondary", size="sm", scale=0)

    audio_player = gr.Audio(
        value=init_wav,
        label="Audio",
        type="filepath",
        interactive=False,
        editable=False,
    )
    detail_plot = gr.Plot(value=init_fig, show_label=False)

    with gr.Accordion("Metadata", open=False):
        meta_json = gr.JSON(value=init_meta)

    def on_refresh(root_dir: str, win: str, sess: str):
        rows, paths, wins, sessions = _scan_table(root_dir, win, sess)
        win_val = win if win in wins else "All"
        sess_val = sess if sess in sessions else "All"
        return (
            rows,
            paths,
            gr.Dropdown(choices=wins, value=win_val),
            gr.Dropdown(choices=sessions, value=sess_val),
        )

    def on_select_row(
        evt: gr.SelectData,
        paths: list[str],
        show_mag: bool,
        show_spec: bool,
    ):
        row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
        if row_idx < 0 or row_idx >= len(paths):
            return "", *(_render_selected(None))
        path_str = paths[row_idx]
        header, wav, fig, meta = _render_selected(
            path_str, show_mag=show_mag, show_spec=show_spec
        )
        return path_str, header, wav, fig, meta

    def on_redraw(path_str: str, show_mag: bool, show_spec: bool):
        return _render_selected(path_str or None, show_mag=show_mag, show_spec=show_spec)

    def on_delete_selected(
        path_str: str,
        root_dir: str,
        win: str,
        sess: str,
        show_mag: bool,
        show_spec: bool,
    ):
        if not path_str:
            gr.Warning("Select a recording first.")
            return (
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                path_str,
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
            )
        try:
            deleted = delete_recording(path_str, allowed_root="data")
            if deleted:
                gr.Info(f"Deleted {Path(path_str).name}")
        except Exception as exc:
            gr.Error(str(exc))
            return (
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                path_str,
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
            )

        rows, paths, wins, sessions = _scan_table(root_dir, win, sess)
        next_path = paths[0] if paths else ""
        header, wav, fig, meta = _render_selected(
            next_path or None, show_mag=show_mag, show_spec=show_spec
        )
        return (
            rows,
            paths,
            gr.Dropdown(choices=wins, value=win if win in wins else "All"),
            gr.Dropdown(choices=sessions, value=sess if sess in sessions else "All"),
            next_path,
            header,
            wav,
            fig,
            meta,
        )

    filter_inputs = [root_dir_box, win_filter, sess_filter]
    filter_outputs = [table, row_paths_state, win_filter, sess_filter]

    refresh_btn.click(on_refresh, inputs=filter_inputs, outputs=filter_outputs)
    root_dir_box.submit(on_refresh, inputs=filter_inputs, outputs=filter_outputs)
    win_filter.change(on_refresh, inputs=filter_inputs, outputs=filter_outputs)
    sess_filter.change(on_refresh, inputs=filter_inputs, outputs=filter_outputs)

    table.select(
        on_select_row,
        inputs=[row_paths_state, show_mag_cb, show_spec_cb],
        outputs=[selected_path_state, detail_header_html, audio_player, detail_plot, meta_json],
    )
    show_mag_cb.change(
        on_redraw,
        inputs=[selected_path_state, show_mag_cb, show_spec_cb],
        outputs=[detail_header_html, audio_player, detail_plot, meta_json],
    )
    show_spec_cb.change(
        on_redraw,
        inputs=[selected_path_state, show_mag_cb, show_spec_cb],
        outputs=[detail_header_html, audio_player, detail_plot, meta_json],
    )
    delete_btn.click(
        on_delete_selected,
        inputs=[
            selected_path_state,
            root_dir_box,
            win_filter,
            sess_filter,
            show_mag_cb,
            show_spec_cb,
        ],
        outputs=[
            table,
            row_paths_state,
            win_filter,
            sess_filter,
            selected_path_state,
            detail_header_html,
            audio_player,
            detail_plot,
            meta_json,
        ],
    )

    return InspectTabRefs(
        on_refresh=on_refresh,
        filter_inputs=filter_inputs,
        filter_outputs=filter_outputs,
    )

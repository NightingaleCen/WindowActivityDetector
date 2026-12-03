"""Main application wiring the Gradio Capture tab and interactive Inspect & Label tab."""

from __future__ import annotations

import argparse
import atexit
from pathlib import Path
import threading
import webbrowser

from fastapi import FastAPI
import gradio as gr
import uvicorn

from host.capture.device import RecorderManager
from host.ui.capture_tab import build_capture_tab
from host.ui.labeler_api import create_labeler_router

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

CUSTOM_CSS = """
.gradio-container {
    max-width: 1680px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 16px 28px !important;
}
.wad-title {
    font-size: 1.25rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    margin: 0 0 6px 0;
}
.wad-section-title {
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    margin: 2px 0 4px 0;
}
.wad-sep {
    border: none;
    border-top: 1px solid rgba(148, 163, 184, 0.25);
    margin: 12px 0;
}
.wad-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 7px 12px;
    border-radius: 6px;
    font-size: 0.875rem;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.06);
}
.wad-bar-rec {
    border-color: rgba(239, 68, 68, 0.45);
    background: rgba(239, 68, 68, 0.10);
}
.wad-bar-warn {
    border-color: rgba(245, 158, 11, 0.45);
    background: rgba(245, 158, 11, 0.10);
}
.wad-bar-err {
    border-color: rgba(220, 38, 38, 0.50);
    background: rgba(220, 38, 38, 0.11);
}
.wad-meta-line {
    font-size: 0.875rem;
    padding: 4px 0;
    line-height: 1.5;
}
.wad-muted {
    opacity: 0.68;
}
.wad-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.wad-dot-muted { background: #94a3b8; }
.wad-dot-ok { background: #10b981; }
.wad-dot-warn { background: #f59e0b; }
.wad-dot-rec { background: #ef4444; }
.wad-dot-err { background: #dc2626; }
.wad-tag {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 4px;
}
.wad-tag-ok {
    background: rgba(16, 185, 129, 0.16);
    color: #10b981;
}
.wad-tag-warn {
    background: rgba(245, 158, 11, 0.18);
    color: #f59e0b;
}
.wad-tip {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    margin-left: 5px;
    border-radius: 50%;
    border: 1px solid rgba(148, 163, 184, 0.50);
    color: #94a3b8;
    font-size: 10px;
    font-weight: 600;
    line-height: 1;
    cursor: help;
    vertical-align: middle;
    user-select: none;
    transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
}
.wad-tip:hover {
    border-color: #60a5fa;
    color: #60a5fa;
    background: rgba(59, 130, 246, 0.14);
}
#wad-floating-tooltip {
    position: fixed;
    z-index: 99999;
    max-width: 280px;
    padding: 8px 11px;
    border-radius: 6px;
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.35);
    font-size: 12px;
    line-height: 1.45;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.12s ease;
}
#wad-labeler-iframe {
    width: 100%;
    height: calc(100vh - 145px);
    min-height: 760px;
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 8px;
    background: #f8fafc;
    display: block;
}
"""

TOOLTIP_JS = """
() => {
    const TIPS = {
        "wad-field-port": "USB serial port of the Arduino Nano 33 BLE Sense (auto-detected when plugged in).",
        "wad-field-description": "Optional short note describing this recording (e.g. gentle open, knock, quiet).",
        "wad-field-window": "Window identifier where the board is mounted (e.g. win1, win2).",
        "wad-field-session": "Session identifier. Increment on a new day, person, or remount so train/test sessions stay separate.",
        "wad-field-mode": "Fixed stops automatically after Duration; Manual records until you click Stop.",
        "wad-field-duration": "Recording length in seconds when Mode is set to Fixed.",
        "wad-field-delay": "Countdown in seconds before capture starts, giving you time to move to the window.",
        "wad-field-mag-capture": "Overlay total acceleration magnitude sqrt(ax^2 + ay^2 + az^2) on the accelerometer plot.",
        "wad-field-spec-capture": "Display the time-frequency audio spectrogram (0-8 kHz, dB scale).",
        "wad-field-mag-inspect": "Overlay total acceleration magnitude sqrt(ax^2 + ay^2 + az^2) on the accelerometer plot.",
        "wad-field-spec-inspect": "Display the time-frequency audio spectrogram (0-8 kHz, dB scale)."
    };

    let bubble = document.getElementById("wad-floating-tooltip");
    if (!bubble) {
        bubble = document.createElement("div");
        bubble.id = "wad-floating-tooltip";
        document.body.appendChild(bubble);
    }

    const showTip = (icon, text) => {
        bubble.textContent = text;
        bubble.style.opacity = "1";
        const rect = icon.getBoundingClientRect();
        const bRect = bubble.getBoundingClientRect();
        let left = rect.left + rect.width / 2 - bRect.width / 2;
        left = Math.max(10, Math.min(window.innerWidth - bRect.width - 10, left));
        let top = rect.top - bRect.height - 8;
        if (top < 10) top = rect.bottom + 8;
        bubble.style.left = `${left}px`;
        bubble.style.top = `${top}px`;
    };

    const hideTip = () => {
        bubble.style.opacity = "0";
    };

    const attachTooltips = () => {
        for (const [id, text] of Object.entries(TIPS)) {
            const root = document.getElementById(id);
            if (!root || root.querySelector(".wad-tip")) continue;
            const target =
                root.querySelector('span[data-testid="block-info"]') ||
                root.querySelector("label span");
            if (!target) continue;

            const icon = document.createElement("span");
            icon.className = "wad-tip";
            icon.textContent = "?";
            icon.setAttribute("aria-label", text);
            icon.addEventListener("mouseenter", () => showTip(icon, text));
            icon.addEventListener("mouseleave", hideTip);
            icon.addEventListener("click", (e) => {
                e.preventDefault();
                e.stopPropagation();
            });
            target.appendChild(icon);
        }
    };

    attachTooltips();
    const observer = new MutationObserver(attachTooltips);
    observer.observe(document.body, { childList: true, subtree: true });
}
"""

HELP_MD = """
**Setup**
1. Install `Arduino_LSM9DS1` (Rev1) or `Arduino_BMI270_BMM150` (Rev2) in Arduino IDE and upload `firmware/stream_capture/stream_capture.ino`.
2. Close Arduino IDE Serial Monitor before clicking **Connect**.
3. If mounting the TinyML Shield on a metal frame, insulate the back of the shield first and tape the USB cable for strain relief.

**Board RGB LED**
- **Blue**: Ready / idle
- **Green**: Streaming 16 kHz PCM audio + ~119 Hz 6-axis IMU
- **Yellow**: Audio ring buffer overflow during capture
- **Red**: Sensor initialization failed

**Signal Plot**
- Drag across any subplot to zoom all channels together; double-click to reset.
"""


REFRESH_LABELER_JS = """
() => {
    const frame = document.getElementById("wad-labeler-iframe");
    if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage({ type: "wad-refresh-labeler" }, "*");
    }
}
"""


def create_app(manager: RecorderManager) -> gr.Blocks:
    """Construct the Gradio Blocks app."""
    with gr.Blocks(title="Window Activity Detector", fill_width=True) as demo:
        gr.HTML('<div class="wad-title">Window Activity Detector</div>')

        with gr.Accordion("Help", open=False):
            gr.Markdown(HELP_MD)

        with gr.Tabs():
            with gr.Tab("Capture"):
                build_capture_tab(manager)

            with gr.Tab("Inspect & Label") as label_tab:
                gr.HTML(
                    '<iframe id="wad-labeler-iframe" src="/labeler" '
                    'title="Inspect &amp; Label"></iframe>'
                )

            label_tab.select(fn=None, js=REFRESH_LABELER_JS)

    return demo


def build_server_app(
    manager: RecorderManager,
    *,
    data_root: Path,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> FastAPI:
    """Create the combined FastAPI app serving both /labeler and the Gradio UI."""
    fastapi_app = FastAPI(title="Window Activity Detector")
    fastapi_app.include_router(create_labeler_router(data_root))

    demo = create_app(manager)
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
    )

    gr.mount_gradio_app(
        fastapi_app,
        demo,
        path="/",
        server_name=host,
        server_port=port,
        allowed_paths=[str(data_root)],
        theme=theme,
        css=CUSTOM_CSS,
        js=TOOLTIP_JS,
    )
    return fastapi_app


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch the Window Activity Detector UI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="HTTP port (default: 7860).")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open the web browser."
    )
    args = parser.parse_args()

    data_root = REPO_ROOT / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    manager = RecorderManager()
    atexit.register(manager.disconnect)

    fastapi_app = build_server_app(
        manager,
        data_root=data_root,
        host=args.host,
        port=args.port,
    )

    url = f"http://{args.host}:{args.port}"
    print(f"Window Activity Detector UI: {url}")
    print(f"Direct Inspect & Label page: {url}/labeler")

    if not args.no_browser:
        timer = threading.Timer(1.0, webbrowser.open, args=[url])
        timer.daemon = True
        timer.start()

    uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="warning")
    return 0

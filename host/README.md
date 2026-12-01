# Host Tools

Host-side Python package for streaming data capture, interactive inspection, and future labeling/ML workflows.

## Quick start

Run from the repository root:

```bash
uv run python host/app.py
```

## Package layout

```text
host/
├── app.py            Launcher for the Gradio Studio UI
├── capture/          Serial binary protocol & thread-safe device recorder
│   ├── protocol.py
│   └── device.py
├── data/             Recording I/O & reusable Plotly visualizations
│   ├── io.py
│   └── plotting.py
└── ui/               Modular Gradio tabs
    ├── app.py
    ├── capture_tab.py
    └── inspect_tab.py
```

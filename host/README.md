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
├── app.py            Launcher for the Studio UI (Capture + Inspect & Label)
├── capture/          Serial binary protocol & thread-safe device recorder
│   ├── protocol.py
│   └── device.py
├── data/             Recording I/O, labels.csv storage, & Plotly visualizations
│   ├── io.py
│   ├── labels.py
│   └── plotting.py
└── ui/               Gradio Capture tab & FastAPI/JS Inspect & Label view
    ├── app.py
    ├── capture_tab.py
    ├── labeler_api.py
    └── static/
        └── labeler.html
```

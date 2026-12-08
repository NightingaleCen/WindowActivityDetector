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
├── data/             Recording I/O, labels.csv, windowing dataloader, & Plotly visualizations
│   ├── io.py
│   ├── labels.py
│   ├── dataset.py    Multi-source recording index, window slicers, & leakage-safe splits
│   ├── transforms.py Pluggable feature & sequence transform interfaces
│   └── plotting.py
└── ui/               Gradio Capture tab & FastAPI/JS Inspect & Label view
    ├── app.py
    ├── capture_tab.py
    ├── labeler_api.py
    └── static/
        └── labeler.html
```

## Dataloader quick start

`host.data` provides a framework-agnostic (NumPy-first) dataloader for notebooks and ML experiments across one or more dataset folders under `data/`:

```python
from host.data import (
    FeatureUnion,
    FunctionExtractor,
    SlidingWindowSlicer,
    load_window_dataset,
)

# Load selected collector folders from data/
ds = load_window_dataset(
    ["dataset_peng", "dataset_diego"],
    slicer=SlidingWindowSlicer(window_s=1.0, stride_s=0.25),
)

# Leakage-safe splits: by recording, chronological time block, or source folder
tr_ds, te_ds, cut_points = ds.split_by_time_block(test_ratio=0.25, gap_s=1.5)
# tr_ds, te_ds = ds.split_by_group(group_key="recording_id", test_ratio=0.2)
# tr_ds, te_ds = ds.split_by_source(["dataset_peng", "dataset_diego"], ["dataset_martijn"])

# Plug in any custom feature extractor (dict -> tabular X) or sequence transform (ndarray -> tensor X)
extractor = FeatureUnion([
    FunctionExtractor(my_imu_features, prefix="imu_"),
    FunctionExtractor(my_audio_features, prefix="aud_"),
])
mat = tr_ds.apply(extractor)  # mat.X, mat.y, mat.feature_names, mat.to_dataframe()
```

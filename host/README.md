# Host Tools

Python scripts for serial data capture, labeling, dataloading, and running the live demo.

## Quick start

Run from the repository root:

```bash
uv run python host/app.py
```

## Structure

```text
host/
├── app.py            Capture and labeling UI launcher
├── auto_label.py     Auto-labeling script for recordings
├── bench_log.py      Serial benchmark logger
├── live_demo.py      Live classification web UI
├── capture/          Serial binary protocol and device recorder
├── data/             Recording I/O, labels, windowing dataloader, and plotting
└── ui/               Gradio capture tab and FastAPI/JS labeler
```

## Dataloader example

```python
from host.data import (
    FeatureUnion,
    FunctionExtractor,
    SlidingWindowSlicer,
    load_window_dataset,
)

ds = load_window_dataset(
    ["dataset_peng", "dataset_diego"],
    slicer=SlidingWindowSlicer(window_s=1.0, stride_s=0.25),
)

tr_ds, te_ds, cut_points = ds.split_by_time_block(test_ratio=0.25, gap_s=1.5)

extractor = FeatureUnion([
    FunctionExtractor(my_imu_features, prefix="imu_"),
    FunctionExtractor(my_audio_features, prefix="aud_"),
])
mat = tr_ds.apply(extractor)
```

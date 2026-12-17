# Window Activity Detector

An IoT ML course project on detecting window events with an Arduino Nano 33 BLE Sense. See [PLAN.md](PLAN.md) for the project goals and tasks.

## Python environment

```bash
# Set up the Python environment from the repository root
uv sync

# Add a project dependency
uv add <package>

# Run a host script
uv run python host/<script>.py
```

## Project structure

```text
.
├── arduino_sketches/  On-device training, federated learning sketch, and PC test harness
├── firmware/          Arduino sketches for hardware check and data streaming
├── host/              Python scripts for capture, labeling, dataloading, and live demo
├── notebooks/         Data inspection and feature study notebooks
├── docs/              Final test report and figures
├── data/              Local data (git-ignored)
├── pyproject.toml     Python project settings and dependencies
└── PLAN.md            Project goals and tasks
```

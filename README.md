# Window Activity Detector

An IoT ML course project on detecting window events with an Arduino Nano 33 BLE Sense. See [PLAN.md](PLAN.md) for the project goals and tasks.

## Python environment

```python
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
├── firmware/       Arduino sketches
├── host/           Python scripts for PC-side processing
├── data/           Local data
├── pyproject.toml  Python project settings and dependencies
└── PLAN.md         Project goals and tasks
```

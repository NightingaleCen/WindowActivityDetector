# Notebooks

Run from the repository root to start JupyterLab.

```bash
uv run jupyter lab --ip=127.0.0.1 --port=8888 --ServerApp.port_retries=0 \
  --ServerApp.root_dir="$PWD/notebooks" --IdentityProvider.token='' \
  --ServerApp.disable_check_xsrf=True
```

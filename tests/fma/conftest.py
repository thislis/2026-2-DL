"""Keep the original PoC-only test command usable without optional extras."""

from importlib.util import find_spec

_required = ("torch", "librosa", "captum", "shap", "streamlit", "pyarrow", "lightgbm")
_missing = [name for name in _required if find_spec(name) is None]
collect_ignore_glob = ["test_*.py"] if _missing else []


def pytest_report_header(config):
    if _missing:
        return "FMA tests require optional extras: uv sync --extra fma --extra gui"

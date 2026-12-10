"""Register the inference-only EXACT observation namespace on demand."""

import os

if os.environ.get("SIM2REAL_EXACT_ADAPTER") == "1":
    import exact_md_adapter  # noqa: F401

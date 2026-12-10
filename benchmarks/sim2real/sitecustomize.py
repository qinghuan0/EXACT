"""Register the inference-only EXACT observation namespace on demand."""

import os
import sys


def _should_load_adapter() -> bool:
    """Skip helper ``python -c`` processes spawned by native libraries."""
    return (
        os.environ.get("SIM2REAL_EXACT_ADAPTER") == "1"
        and sys.argv[0] != "-c"
    )


if _should_load_adapter():
    import exact_md_adapter  # noqa: F401

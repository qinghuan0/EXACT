# exact HumanTracker inclusion kit

This directory contains the reproducible evaluation command,
[config.yaml](config.yaml), README-table formatter, and issue draft for adding `exact` to
[GalaxyGeneralRobotics/HumanTracker](https://github.com/GalaxyGeneralRobotics/HumanTracker).

Defaults identify the model as `exact`, organization `UCAS`, and the public
inference repository https://github.com/qinghuan0/MotionChallenge-exact. The Hugging Face
weights URL is intentionally left configurable.

The runner validates the fixed 2,500-clip test split and always emits the
`whole_body` termination setting with CPU ONNX and CPU HumanScore backends.
Large result JSON files and policy weights stay outside Git.

Format the category table row

```bash
python benchmarks/humantracker/format_readme_table.py \
  --input /path/to/exact-humantracker.json
```

Fill the measured aggregate and category table values in `ISSUE_TEMPLATE.md`
from the completed `format_readme_table.py` output before opening the issue.

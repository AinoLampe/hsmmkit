# Presets

A **preset** (kind `preset`, entry-point group `hsmmkit.preset`) is a validated YAML configuration with an optional
generator of the synthetic data it refers to. Names are namespaced per package (`core/...` for the core).

```python
from hsmmkit.presets import Preset, register_preset

register_preset(
    Preset(
        name="mypkg/demo",
        description="One line shown by `presets list`.",
        yaml=YAML_TEXT,
        fixture=lambda seed: {"data/demo.csv": make_frame(seed)},  # relative path -> DataFrame
    )
)
```

`hsmmkit presets list|show|write` read the registry, so a preset of an installed package appears without any
change to `hsmmkit`. `presets write NAME DIR` writes the YAML and the fixture files below `DIR`. A preset must
validate against the schema of the application that ships it, build with every feature gate open and fit its own
fixture; the core presets' smoke tests (`tests/integration/test_e16_t05_presets.py`) are the template.

# Quickstart

<!-- Implements: NFR-16 -->

Install (`uv sync` in a checkout, or `pip install 'hsmmkit[plot]'`), then fit, decode and plot the labelled
segmentation preset on its synthetic data. The preset is a validated configuration with a data generator
(`hsmmkit presets list` shows them all); the reduced iteration count keeps the run to a few minutes on a CPU.

```python
import os, tempfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hsmmkit import plot
from hsmmkit.inference.decode import decode
from hsmmkit.presets import write_preset
from hsmmkit.project import Project

work = tempfile.mkdtemp()
write_preset("core/segmentation_gaussian_ltr", work)  # YAML + data/sensor_windows.parquet
os.chdir(work)  # the YAML's data path is relative
project = Project.from_yaml(
    "segmentation_gaussian_ltr.yaml", {"estimation.restarts": 1, "estimation.max_iter": 15}
)
batch = project.load_batch()  # 50 sequences, 40 % of the steps labelled
fit = project.fit(batch)  # GEM on the explicit-duration engine
posts = decode(fit, batch, samples=100)  # one PosteriorResult per sequence
fig, axes = plt.subplots(2, 1, sharex=True)
plot.regimes.observations(posts[0], batch.sequences[0], ax=axes[0])
plot.regimes.segments(posts[0], ax=axes[1])
fig.savefig("segments.png")
```

The same run from the command line (the configuration decides everything else):

```bash
hsmmkit presets write core/segmentation_gaussian_ltr work/ && cd work
hsmmkit validate-config segmentation_gaussian_ltr.yaml
hsmmkit fit segmentation_gaussian_ltr.yaml                 # -> runs/.../*.hsmm/, fit_report.json
hsmmkit decode segmentation_gaussian_ltr.yaml --model runs/segmentation_gaussian_ltr/segmentation_gaussian_ltr.hsmm
```

For your own data write a configuration that points at a file (`kind: csv`, `parquet`, `numpy`, ...); the
[Concepts](concepts.md) page explains the pieces, [Data sources](data_sources.md) and
[Preparation](preparation.md) the data side, and the [tutorials](../tutorials/index.md) go further.

# %% [markdown]
# # Segmentation of labelled sessions
#
# A core `hsmmkit` workflow without any finance concept: sensor sessions of 3-dimensional sensor windows, a
# left-to-right model with four regimes (per-state duration laws, full-covariance Gaussians), partially
# labelled data, GEM estimation, posterior boundary uncertainty (FFBS), segmentation metrics,
# sequence cross-validation and an online stream with alerts.
#
# Run it with `uv run nox -s tutorials` (or `python docs/tutorials/segmentation.py`); the numbers asserted at the
# end are the ones the documentation quotes.

# %%
import os
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ruamel.yaml import YAML

from hsmmkit.config.schema import parse_project_config
from hsmmkit.data.batch import SequenceBatch
from hsmmkit.plugins import REGISTRY
from hsmmkit.presets import write_preset
from hsmmkit.project import Project

warnings.simplefilter("ignore")
started = time.time()
work = Path(tempfile.mkdtemp(prefix="hsmmkit_segmentation_"))
os.chdir(work)  # the preset's data path is relative

# %% [markdown]
# ## 1. The preset and its synthetic data
#
# `presets write` is `hsmmkit presets write core/segmentation_gaussian_ltr work/`: the YAML plus the parquet
# file it refers to. `activity` holds the labels that are known (about 40 %, the rest is NaN); `regime` is the
# complete truth, kept for evaluation only.

# %% [markdown]
# To keep the tutorial to a few minutes on a CPU, it uses the first 24 sessions cropped to 250 steps (the
# preset's `model.d_max` is lowered to 250 accordingly; an absorbing regime needs `d_max >= T` for its posterior).

# %%
write_preset("core/segmentation_gaussian_ltr", work, seed=0)
data_path = work / "data" / "sensor_windows.parquet"
frame = pd.read_parquet(data_path)
frame = frame[frame["session_id"] < 24].groupby("session_id").head(250).reset_index(drop=True)
frame.to_parquet(data_path, index=False)
print(frame.groupby("session_id").size().describe()[["count", "min", "max"]].to_dict())
print("labelled share:", round(float(frame["activity"].notna().mean()), 2))

# %% [markdown]
# ## 2. Fit with GEM and labels
#
# The last 4 sessions are held out. The fit uses the 20 others; their labelled steps constrain the posterior
# (`data.labels`), the initial values come from the labels (`estimation.init: labels`).

# %%
project = Project.from_yaml(
    work / "segmentation_gaussian_ltr.yaml",
    {"estimation.restarts": 1, "estimation.max_iter": 15, "evaluation.cv.folds": 3, "model.d_max": 250},
    out_dir=work / "out",
)
batch = project.load_batch()
train = SequenceBatch(batch.sequences[:20], batch.bucket_edges, batch.ids[:20])
held_out = SequenceBatch(batch.sequences[20:], batch.bucket_edges, batch.ids[20:])
fit = project.fit(train)
print("estimator:", fit.estimator, "| converged:", fit.converged, "| loglik:", round(fit.loglik, 1))

# %% [markdown]
# ## 3. Decode with FFBS bands and score the segmentation
#
# `samples=R` draws `R` exact posterior regime paths (forward filtering, backward sampling); their disagreement
# gives the probability that a segment starts at each step (`boundary_prob`). The segmentation metrics compare
# the Viterbi path with the true regimes: boundary F1 within 5 steps, covering and the adjusted Rand index.

# %%
from hsmmkit.inference.decode import decode

posts = decode(fit, held_out, samples=200, seed=0)
truth = {sid: frame.loc[frame["session_id"] == int(sid), "regime"].to_numpy() for sid in held_out.ids}
scores: dict[str, list[float]] = {"boundary_f1": [], "covering": [], "ari": []}
for sid, post in zip(held_out.ids, posts, strict=True):
    for name in scores:
        metric = REGISTRY.get("metric", name)
        scores[name].append(float(metric(posterior=post, labels=truth[sid], boundary_tolerance=5)))
summary = {name: round(float(np.mean(v)), 3) for name, v in scores.items()}
print("held-out segmentation scores:", summary)

# %% [markdown]
# ## 4. Plots
#
# `hsmmkit.plot` returns matplotlib axes; the figures are not committed, they appear in the built documentation
# only when the tutorial runs with a display-less backend (`MPLBACKEND=Agg`).

# %%
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hsmmkit import plot

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    plot.regimes.observations(posts[0], held_out.sequences[0], 0, ax=axes[0])
    plot.regimes.segments(posts[0], ax=axes[1])
    plot.regimes.probabilities(posts[0], ax=axes[2])
    fig.savefig(work / "segmentation.png", dpi=80)
    plt.close(fig)
    print("figure written")
except ImportError:
    print("matplotlib (extra `plot`) is not installed: plots skipped")

# %% [markdown]
# ## 5. Sequence cross-validation
#
# `evaluation.cv` holds out whole sequences (`sequence_kfold`); each fold refits the model on the others.

# %%
cv = project.cross_validate()
print(cv.summary.round(3).to_string() if hasattr(cv, "summary") else cv)

# %% [markdown]
# ## 6. Online stream with alerts
#
# The online filter needs the `expanded` engine, so this step uses the same left-to-right structure with
# phase-type (negative-binomial) sojourns instead of the explicit per-state laws. A held-out session streams
# through `Project.online`; the alert rule of the preset (regime 3 with `p_on = 0.8`, `p_off = 0.5`) reports when
# the last regime is entered.

# %%
yaml = YAML(typ="safe")
with (work / "segmentation_gaussian_ltr.yaml").open() as fh:
    raw = yaml.load(fh)
raw["model"].update({"engine": "expanded", "left_censored": False})
raw["model"].pop("d_max", None)
raw["model"]["duration"] = {
    "family": "negbin",
    "r": [2, 2, 2, 2],
    "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [35.0, 50.0, 15.0, 40.0]}},
}
raw["estimation"] = {"method": "map", "restarts": 1, "max_iter": 30, "init": ["labels"], "device": "cpu"}
raw["data"]["sequences"]["bucket_edges"] = list(raw["data"]["sequences"]["bucket_edges"])
raw["evaluation"].pop("cv", None)
raw["evaluation"]["metrics"] = ["bic"]
raw["output"] = {"write": ["posterior"]}
online_project = Project(parse_project_config(raw), config_dir=work, out_dir=work / "out_online")
online_fit = online_project.fit(train)
session = online_project.online(online_fit, lag=online_project.config.online.lag)
sid = held_out.ids[0]
stream = frame[frame["session_id"] == int(sid)][["acc_x", "acc_y", "acc_z"]].reset_index(drop=True)
out = session.push_many(stream)
events = [e.to_dict() for e in session.events]
print("streamed", len(out), "rows;", "alert events:", [(e["t"], e["kind"]) for e in events])
online_regime = out[[c for c in out.columns if c.startswith("filtered_")]].to_numpy().argmax(axis=1)
print("online regimes visited:", sorted(set(online_regime.tolist())))

# %% [markdown]
# ## 7. What the tutorial asserts

# %%
assert fit.converged
assert summary["boundary_f1"] >= 0.8, summary
assert summary["covering"] >= 0.8, summary
assert summary["ari"] >= 0.8, summary
assert len(cv.summary) > 0
assert out.shape[0] == len(stream)
assert any(e["kind"] == "on" for e in events), events  # the regime-3 alert fired on the stream
assert np.isfinite(out[[c for c in out.columns if c.startswith("smoothed_")]].to_numpy()[-1]).all()
elapsed = time.time() - started
print(f"tutorial finished in {elapsed:.0f} s")

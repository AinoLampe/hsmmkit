# conda-forge recipe for hsmmkit

`meta.yaml` is the recipe in the staged-recipes layout: copy this directory to `recipes/hsmmkit/` of a fork of
[`conda-forge/staged-recipes`](https://github.com/conda-forge/staged-recipes) and open the pull request. The
feedstock itself is created by the conda-forge bots once that pull request is merged; the merge is tracked in
E17-T04.

## Before the pull request

1. The release (or release candidate) must exist on PyPI. Set `version` and the sdist `sha256` in `meta.yaml`
   (`grayskull pypi hsmmkit` produces both; the placeholder checksum is zeros on purpose, so a recipe that was
   not updated cannot build).
2. Lint and build locally: `conda smithy recipe-lint recipe/` and `conda build recipe/`.
3. Keep the run requirements equal to `[project].dependencies` of `pyproject.toml`; the CI of staged-recipes
   runs `pip check` (listed in the recipe tests).

## Decisions

* **One `noarch: python` output.** The package is pure Python; platform differences live in `jax` / `jaxlib`.
* **Extras are not separate outputs.** `hsmmkit-plot`-style outputs would multiply the feedstock for a handful of
  packages that conda-forge already provides. The optional integrations are listed under `run_constrained`
  (versions are constrained if installed, nothing extra is pulled in), and the documentation tells users to
  install them next to the package: `conda install -c conda-forge hsmmkit matplotlib-base scikit-learn xarray`
  or `... numpyro arviz` for sampling. The GPU extra (`jax[cuda12]`) is a `pip` install of CUDA wheels and has no
  conda equivalent here.
* **Python >= 3.13** as in `pyproject.toml`.
* **No Windows package.** conda-forge has no `jaxlib` for win-64, so the solver cannot build the environment there.
  The recipe states `__unix` as a run requirement (the conda-forge idiom for a noarch package that is not
  installable on Windows). Windows users install with `pip` (CPU wheels of `jax`) or use WSL2.

## Release plumbing

PyPI and TestPyPI use trusted publishing (`.github/workflows/release.yml`): create the projects, add this
repository and workflow as a trusted publisher (environments `pypi` and `testpypi`), and give the `pypi`
environment required reviewers. Install smoke tests run nightly and on release tags
(`.github/workflows/smoke-install.yml`: Linux, an Ubuntu container as the WSL2 equivalent, and macOS as a
best-effort job that does not block).

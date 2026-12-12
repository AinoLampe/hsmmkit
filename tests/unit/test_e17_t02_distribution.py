"""E17-T02: distribution metadata, release and smoke-install workflows, conda recipe consistency."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _project() -> dict[str, object]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]  # type: ignore[no-any-return]


def _workflow(name: str) -> dict[str, object]:
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_e17_t02_project_metadata_is_complete() -> None:
    """Classifiers (3.13+, OS independent, science, Apache-2.0), URLs and the long description are set."""
    meta = _project()
    classifiers = set(meta["classifiers"])  # type: ignore[call-overload]
    assert "Programming Language :: Python :: 3.13" in classifiers
    assert "Operating System :: OS Independent" in classifiers
    assert "Intended Audience :: Science/Research" in classifiers
    assert not any(c.startswith("License ::") for c in classifiers)  # PEP 639: not with an SPDX expression
    assert meta["license"] == "Apache-2.0"
    assert {"Documentation", "Source", "Changelog"} <= set(meta["urls"])  # type: ignore[call-overload]
    assert meta["readme"] == "README.md"
    assert (ROOT / "src" / "hsmmkit" / "py.typed").is_file()  # the `Typing :: Typed` classifier


def test_e17_t02_readme_is_domain_neutral_with_a_regimekit_note() -> None:
    """The long description names no market term and mentions `regimekit` only as the example extension."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for term in ("returns", "tickers", "trading", "providers"):
        assert term not in text.lower(), term
    assert "example extension" in text
    assert text.count("regimekit") == 1


def test_e17_t02_release_workflow_publishes_through_trusted_publishing() -> None:
    """TestPyPI on `v*rc*` tags, PyPI on final tags, both OIDC (`id-token: write`) with their environments."""
    jobs = _workflow("release.yml")["jobs"]  # type: ignore[index]
    assert {"build", "github-release", "testpypi", "verify-testpypi", "pypi"} <= set(jobs)
    assert jobs["testpypi"]["environment"] == "testpypi"
    assert jobs["pypi"]["environment"] == "pypi"
    for job in ("testpypi", "pypi"):
        assert jobs[job]["permissions"] == {"id-token": "write"}
    assert "rc" in jobs["testpypi"]["if"]
    assert "!contains(github.ref_name, 'rc')" in jobs["pypi"]["if"]
    assert "twine check" in str(jobs["build"]["steps"])
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "pypa/gh-action-pypi-publish@release/v1" in text
    assert "https://test.pypi.org/legacy/" in text
    assert "password:" not in text  # no stored token


def test_e17_t02_smoke_install_matrix_covers_the_variants_and_platforms() -> None:
    """Linux, an Ubuntu container and macOS (non-blocking) x core / integrations / bayes."""
    workflow = _workflow("smoke-install.yml")
    jobs = workflow["jobs"]  # type: ignore[index]
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on` as true
    assert "schedule" in triggers
    assert triggers["push"]["tags"] == ["v*"]
    for job in ("linux", "ubuntu-container", "macos"):
        extras = [v["extras"] for v in jobs[job]["strategy"]["matrix"]["variant"]]
        assert extras == ["", "plot,sklearn,xarray", "bayes"], job
    assert jobs["macos"]["continue-on-error"] is True
    assert "continue-on-error" not in jobs["linux"]
    assert jobs["ubuntu-container"]["container"] == "ubuntu:24.04"


def test_e17_t02_recipe_run_requirements_match_pyproject() -> None:
    """The conda recipe (v1 format) lists the project dependencies as `run` requirements."""
    import yaml

    assert not (ROOT / "recipe" / "meta.yaml").exists(), "conda-forge asks for the v1 format (recipe.yaml)"
    recipe = yaml.safe_load((ROOT / "recipe" / "recipe.yaml").read_text(encoding="utf-8"))
    assert recipe["schema_version"] == 1
    run = {str(item).split(" ")[0] for item in recipe["requirements"]["run"]} - {"python", "jaxlib", "__unix"}
    deps = {re.split(r"[<>=\[ ]", d)[0] for d in _project()["dependencies"]}  # type: ignore[attr-defined]
    assert run == {d.lower() for d in deps}
    assert recipe["build"]["noarch"] == "python"
    assert "hatchling" in recipe["requirements"]["host"]
    assert "hsmmkit = hsmmkit.cli.app:main" in recipe["build"]["python"]["entry_points"]
    assert recipe["requirements"]["run_constraints"]
    assert "__unix" in recipe["requirements"]["run"]  # conda-forge has no jaxlib for win-64
    assert recipe["tests"][0]["python"]["pip_check"] is True
    version = _project()["version"]  # type: ignore[index]
    assert recipe["context"]["version"] == version
    assert re.fullmatch(r"[0-9a-f]{64}", recipe["source"]["sha256"])


def test_e17_t02_smoke_script_checks_lazy_extras_and_the_selftest() -> None:
    """`tools/smoke_install.py` is importable and answers `--help` (it checks the installed package)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("smoke_install", ROOT / "tools" / "smoke_install.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert set(module.FORBIDDEN) == {"matplotlib", "sklearn", "numpyro", "arviz", "xarray", "scipy"}
    with pytest.raises(SystemExit) as raised:
        module.main(["--extras", "nonsense", "--help"])
    assert raised.value.code == 0

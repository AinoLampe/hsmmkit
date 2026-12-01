"""E17-T03 AC2: the deprecation helper, the policy checks and the deprecations table."""

from __future__ import annotations

import re
import tomllib
import warnings
from pathlib import Path

import pytest

import hsmmkit
from hsmmkit.utils import deprecation
from hsmmkit.utils.deprecation import DEPRECATIONS, deprecated, parse_version, warn_deprecated
from hsmmkit.utils.errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]


def test_e17_t03_parse_version() -> None:
    """`MAJOR.MINOR.PATCH` parses; anything else is a `ConfigError`."""
    assert parse_version("0.5.0") == (0, 5, 0)
    with pytest.raises(ConfigError):
        parse_version("0.5")
    with pytest.raises(ConfigError):
        parse_version("0.5.0rc1")


def test_e17_t03_decorator_warns_names_the_removal_version_and_registers() -> None:
    """A decorated function warns with the removal version and the replacement, and is registered."""
    before = len(DEPRECATIONS)

    @deprecated("0.3.0", "0.5.0", "new_function", name="old_function")
    def old_function(x: int) -> int:
        return x + 1

    assert len(DEPRECATIONS) == before + 1
    with pytest.warns(DeprecationWarning, match=r"old_function.*0\.3\.0.*0\.5\.0.*new_function"):
        assert old_function(1) == 2
    DEPRECATIONS.pop()


def test_e17_t03_decorator_on_a_class_warns_on_construction() -> None:
    """Instantiating a deprecated class warns and still builds the object."""
    before = len(DEPRECATIONS)

    @deprecated("0.3.0", "0.5.0", "NewThing", name="OldThing")
    class OldThing:
        def __init__(self, value: int) -> None:
            self.value = value

    with pytest.warns(DeprecationWarning, match="OldThing"):
        assert OldThing(3).value == 3
    DEPRECATIONS[before:] = []


def test_e17_t03_two_minor_cycle_is_enforced() -> None:
    """`0.y` -> removal no earlier than `0.(y+2)`; removal must come after the deprecation."""
    with pytest.raises(ConfigError, match="two-minor"):
        deprecated("0.3.0", "0.4.0", "x")
    with pytest.raises(ConfigError, match="after"):
        deprecated("0.3.0", "0.3.0", "x")
    deprecated("0.3.0", "0.5.0", "x")  # exactly two minors: allowed
    with pytest.raises(ConfigError, match="major"):
        deprecated("1.2.0", "1.4.0", "x")


def test_e17_t03_warn_deprecated_registers_once() -> None:
    """A key or option is announced with `warn_deprecated`; repeated calls register one entry."""
    before = len(DEPRECATIONS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            warn_deprecated("config key `a.b`", "0.3.0", "0.5.0", "`a.c`")
    assert len(caught) == 2
    assert len(DEPRECATIONS) == before + 1
    DEPRECATIONS.pop()


def test_e17_t03_no_deprecation_outlives_its_removal_version() -> None:
    """Every registered deprecation is removed in a version after the current one."""
    current = parse_version(hsmmkit.__version__.split("+")[0].split("rc")[0])
    overdue = [d for d in DEPRECATIONS if parse_version(d.remove_in) <= current]
    assert not overdue, overdue
    assert deprecation.DEPRECATIONS is DEPRECATIONS


def _table_rows() -> list[list[str]]:
    text = (ROOT / "docs" / "guide" / "deprecations.md").read_text(encoding="utf-8")
    rows = [
        [c.strip() for c in line.strip().strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("|") and not set(line) <= set("|- ")
    ]
    return rows[1:]  # drop the header


def test_e17_t03_table_rows_follow_the_policy() -> None:
    """Each row has item / since / removed in / replacement, with the two-minor rule respected."""
    rows = _table_rows()
    assert rows, "the table lists at least the `mcmc` extra"
    for item, since, removed, replacement in rows:
        assert item
        assert replacement
        s, r = parse_version(since), parse_version(removed)
        assert r[0] > s[0] or r[1] >= s[1] + 2, item


def test_e17_t03_mcmc_extra_is_removed_for_0_5_0() -> None:
    """AC2: the `mcmc` alias is gone from `pyproject.toml`; the table and a changelog entry record it."""
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert "mcmc" not in extras
    assert any("hsmmkit[mcmc]" in row[0] and row[2] == "0.5.0" for row in _table_rows())
    fragment = (ROOT / "changelog.d" / "E17-T03.removal.md").read_text(encoding="utf-8")
    assert "mcmc" in fragment
    assert re.search(r"bayes", fragment)

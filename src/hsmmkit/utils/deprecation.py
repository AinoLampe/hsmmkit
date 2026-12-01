"""Deprecation helpers (ADR-0025, E17-T03).

`deprecated(since, remove_in, alternative)` decorates a function or class; `warn_deprecated(...)` announces a
config key, option or other non-callable. Both emit a `DeprecationWarning` that names the removal version
and the replacement, and record the deprecation in `DEPRECATIONS`, which
`tests/unit/test_e17_t03_deprecations.py` checks against `hsmmkit.__version__` (nothing may outlive its
removal version) and against the two-minor rule (`0.y` deprecations are removed no earlier than `0.(y+2)`).
"""

from __future__ import annotations

import functools
import re
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from hsmmkit.utils.errors import ConfigError

__all__ = ["DEPRECATIONS", "Deprecation", "deprecated", "parse_version", "warn_deprecated"]

F = TypeVar("F", bound=Callable[..., Any])
_IN_INIT = threading.local()
_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def parse_version(text: str) -> tuple[int, int, int]:
    """`"0.5.0"` -> `(0, 5, 0)`; pre-release suffixes are not accepted here (use the final version).

    Raises:
        ConfigError: not `MAJOR.MINOR.PATCH`.
    """
    match = _VERSION.match(text)
    if match is None:
        raise ConfigError(f"version {text!r} is not MAJOR.MINOR.PATCH", path="version")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


@dataclass(frozen=True)
class Deprecation:
    """One announced removal."""

    item: str
    since: str
    remove_in: str
    alternative: str


DEPRECATIONS: list[Deprecation] = []
"""Every deprecation registered so far (decorated callables register when they are decorated)."""


def _check_cycle(since: str, remove_in: str) -> None:
    s, r = parse_version(since), parse_version(remove_in)
    if r <= s:
        raise ConfigError(f"remove_in {remove_in} must be after since {since}", path="deprecated")
    if s[0] == 0 and r[0] == 0 and r[1] < s[1] + 2:
        raise ConfigError(
            f"a feature deprecated in {since} cannot be removed before 0.{s[1] + 2}.0 (two-minor cycle)",
            path="deprecated",
        )
    if s[0] >= 1 and r[0] <= s[0]:
        raise ConfigError(
            f"from 1.0 a feature deprecated in {since} is removed in a later major release", path="deprecated"
        )


def _message(item: str, since: str, remove_in: str, alternative: str) -> str:
    return f"{item} is deprecated since {since} and will be removed in {remove_in}; use {alternative}"


def warn_deprecated(
    item: str, since: str, remove_in: str, alternative: str, *, stacklevel: int = 2, register: bool = True
) -> None:
    """Emit the `DeprecationWarning` for `item` and record it (once per distinct deprecation)."""
    _check_cycle(since, remove_in)
    entry = Deprecation(item, since, remove_in, alternative)
    if register and entry not in DEPRECATIONS:
        DEPRECATIONS.append(entry)
    warnings.warn(_message(item, since, remove_in, alternative), DeprecationWarning, stacklevel=stacklevel)


def deprecated(since: str, remove_in: str, alternative: str, *, name: str | None = None) -> Callable[[F], F]:
    """Decorator: calling the function (or instantiating the class) warns; the deprecation is registered now.

    Raises:
        ConfigError: (at decoration time) a version is malformed or the cycle is shorter than two minors.
    """
    _check_cycle(since, remove_in)

    def wrap(obj: F) -> F:
        item = name or f"{obj.__module__}.{obj.__qualname__}"
        entry = Deprecation(item, since, remove_in, alternative)
        if entry not in DEPRECATIONS:
            DEPRECATIONS.append(entry)
        message = _message(item, since, remove_in, alternative)
        if isinstance(obj, type):
            target: Any = obj
            original_init = target.__init__

            @functools.wraps(original_init)
            def init(self: Any, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
                # a deprecated subclass of a deprecated class warns once, at the outermost constructor call
                outer = not getattr(_IN_INIT, "active", False)
                if outer:
                    warnings.warn(message, DeprecationWarning, stacklevel=2)
                _IN_INIT.active = True
                try:
                    original_init(self, *args, **kwargs)
                finally:
                    _IN_INIT.active = not outer

            target.__init__ = init
            return obj

        @functools.wraps(obj)
        def inner(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            warnings.warn(message, DeprecationWarning, stacklevel=2)
            return obj(*args, **kwargs)

        return inner  # type: ignore[return-value]

    return wrap

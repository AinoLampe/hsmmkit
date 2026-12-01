"""Component registries (E10-T02a, FR-G05, D15, D24): one typed place for every named component.

Every named component of the framework (emission and duration families, metrics, initialization
strategies, covariate forecasters, and from later tickets sources, clocks, transforms and presets) is
registered here under a *kind* and a *name*. Extension packages contribute components by registering them;
they never patch core objects (D24).

Registration happens at import time of the module that defines the component (usually through the
`register` decorator). `Registry.get`, `names` and `entries` only read, so no locks are needed.

Plug-in discovery (E16-T04, ADR-0017): on its first use the registry scans the entry-point groups
`hsmmkit.<kind>` (`PLUGIN_GROUP_PREFIX`); the entry-point name is the component name and its value
`module:object` is the component. Plug-ins are *loaded lazily*: `names` lists them without importing
anything, `get` (and `entries`) import the module on first use. A plug-in module exposes the object through
the entry point and does not call `register` itself. A name offered twice (by two distributions, or by a
distribution and the core) is a `ConfigError` naming both; there is no override.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Literal, TypeVar

from hsmmkit.utils.errors import ConfigError

Kind = Literal[
    "emission",
    "duration",
    "metric",
    "source",
    "clock",
    "transform",
    "init",
    "covariate_forecaster",
    "preset",
    "estimator",
    "splitter",
    "ppc_statistic",
]
KINDS: tuple[str, ...] = (
    "emission",
    "duration",
    "metric",
    "source",
    "clock",
    "transform",
    "init",
    "covariate_forecaster",
    "preset",
    "estimator",
    "splitter",
    "ppc_statistic",
)

T = TypeVar("T")

CORE_PROVENANCE = "hsmmkit.core"
PLUGIN_GROUP_PREFIX = "hsmmkit."
PLUGIN_KINDS: tuple[str, ...] = (
    "emission",
    "duration",
    "metric",
    "source",
    "clock",
    "transform",
    "init",
    "preset",
    "splitter",
    "estimator",
    "ppc_statistic",
)
"""Kinds a plug-in may contribute (entry-point group `hsmmkit.<kind>`)."""


@dataclass
class PluginInfo:
    """One entry point found by discovery: where it comes from and whether it loaded."""

    kind: str
    name: str
    value: str
    distribution: str
    version: str
    status: str = "not loaded"  # "not loaded", "loaded" or "failed to load: <reason>"


@dataclass(frozen=True)
class Entry:
    """One registered component.

    Attributes:
        kind: The registry kind.
        name: The name (the config's own spelling).
        obj: The registered object (a class, a function, a factory, ...).
        provenance: Where it came from, e.g. `"hsmmkit.core"` or an extension package.
    """

    kind: Kind
    name: str
    obj: Any
    provenance: str


def provenance_of(module: str) -> str:
    """Provenance label of a module name: core, or the top-level package of an extension."""
    if module == "hsmmkit" or module.startswith("hsmmkit."):
        return CORE_PROVENANCE
    return module.partition(".")[0] or "unknown"


def _caller_provenance(depth: int) -> str:
    module = str(sys._getframe(depth).f_globals.get("__name__", ""))
    return provenance_of(module)


class Registry:
    """Typed registries, one per `Kind` (see the module docstring)."""

    def __init__(self) -> None:
        """Create empty registries for every kind."""
        self._entries: dict[str, dict[str, Entry]] = {kind: {} for kind in KINDS}
        self._plugins: dict[str, dict[str, tuple[PluginInfo, Any]]] = {kind: {} for kind in KINDS}
        self._discovered = False
        self._conflicts: dict[tuple[str, str], str] = {}

    def _kind(self, kind: str) -> dict[str, Entry]:
        try:
            return self._entries[kind]
        except KeyError:
            raise ConfigError(f"unknown registry kind {kind!r}; kinds: {', '.join(KINDS)}") from None

    def _load(self, kind: str, name: str) -> None:
        """Import the plug-in `name` of `kind` (once); raises `ConfigError` naming its distribution."""
        info, ep = self._plugins[kind][name]
        if (kind, name) in self._conflicts:
            raise ConfigError(self._conflicts[(kind, name)])
        if info.status.startswith("failed"):
            raise ConfigError(f"plug-in {kind} '{name}' of {info.distribution} {info.version}: {info.status}")
        clash = self._entries[kind].get(name)
        if clash is not None:  # a core module imported after the scan registered the name
            self._conflict(
                kind,
                name,
                f"{kind} '{name}' of {info.distribution} {info.version} clashes with {clash.provenance} "
                "(plug-ins cannot override a registered component)",
            )
            raise ConfigError(self._conflicts[(kind, name)])
        try:
            obj = ep.load()
        except Exception as exc:  # a plug-in may fail in any way: report it against its distribution
            info.status = f"failed to load: {type(exc).__name__}: {exc}"
            raise ConfigError(
                f"plug-in {kind} '{name}' of {info.distribution} {info.version} {info.status}"
            ) from exc
        info.status = "loaded"
        self._entries[kind][name] = Entry(kind, name, obj, info.distribution)  # type: ignore[arg-type]

    def register(self, kind: Kind, name: str, obj: object, *, provenance: str, replace: bool = False) -> None:
        """Register `obj` as `name` of `kind`.

        Args:
            kind: Registry kind.
            name: Name under which the component is looked up.
            obj: The component.
            provenance: Origin label (`"hsmmkit.core"` or an extension package).
            replace: Overwrite an existing entry (used by the metric facade's `replace=True`).

        Raises:
            ConfigError: the name is taken and `replace` is false; the message names both provenances.
        """
        entries = self._kind(kind)
        old = entries.get(name)
        if old is None and not replace and name in self._plugins[kind]:
            info = self._plugins[kind][name][0]
            raise ConfigError(
                f"{kind} '{name}' is already offered by plug-in {info.distribution} {info.version}; "
                f"cannot register it again from {provenance}"
            )
        if old is not None and not replace:
            raise ConfigError(
                f"{kind} '{name}' is already registered by {old.provenance}; "
                f"cannot register it again from {provenance}"
            )
        entries[name] = Entry(kind, name, obj, provenance)

    def get(self, kind: Kind, name: str) -> Any:  # noqa: ANN401  (kinds hold different object types)
        """The component registered as `name`.

        Raises:
            ConfigError: unknown name; the message lists every registered name with its provenance.
        """
        self._discover()
        entries = self._kind(kind)
        if name in self._plugins[kind] and (kind, name) in self._conflicts:
            raise ConfigError(self._conflicts[(kind, name)])
        if name not in entries and name in self._plugins[kind]:
            self._load(kind, name)
        entry = entries.get(name)
        if entry is None:
            listing = ", ".join(f"{e.name} ({e.provenance})" for e in self.entries(kind)) or "<none>"
            raise ConfigError(f"unknown {kind} '{name}'; registered: {listing}")
        return entry.obj

    def names(self, kind: Kind) -> tuple[str, ...]:
        """Sorted registered names of `kind`, plug-ins included (listing a plug-in imports nothing)."""
        self._discover()
        return tuple(sorted({*self._kind(kind), *self._plugins[kind]}))

    def entries(self, kind: Kind) -> tuple[Entry, ...]:
        """Entries of `kind`, sorted by name; this imports the plug-ins of the kind.

        A plug-in that fails to load is left out (its status is in `plugin_infos`); `get` raises for it.
        """
        self._discover()
        entries = self._kind(kind)
        for name in sorted(self._plugins[kind]):
            if name not in entries:
                try:
                    self._load(kind, name)
                except ConfigError:
                    continue
        return tuple(entries[n] for n in sorted(entries))

    def has(self, kind: Kind, name: str) -> bool:
        """Whether `name` is registered for `kind` (a plug-in counts, without being imported)."""
        self._discover()
        return name in self._kind(kind) or name in self._plugins[kind]

    def is_registered(self, kind: Kind, name: str) -> bool:
        """Whether `name` is registered by code already imported (no discovery: safe at import time)."""
        return name in self._kind(kind)

    def plugin_infos(self, kind: str | None = None, *, load: bool = False) -> list[PluginInfo]:
        """The discovered plug-in entry points (`load=True` imports each to report its load status)."""
        self._discover()
        infos: list[PluginInfo] = []
        for k in KINDS:
            if kind not in (None, k):
                continue
            for name in sorted(self._plugins[k]):
                if load and name not in self._entries[k]:
                    with contextlib.suppress(ConfigError):  # the failure is the status of the entry
                        self._load(k, name)
                infos.append(self._plugins[k][name][0])
        return infos

    def _discover(self) -> None:
        """Scan the `hsmmkit.<kind>` entry-point groups once (nothing is imported).

        A name offered by two distributions, or by a distribution and the core, is recorded as a conflict of
        that name only: requesting it raises a `ConfigError` naming both, every other name keeps working.
        """
        if self._discovered:
            return
        self._discovered = True
        for kind in PLUGIN_KINDS:
            for ep in metadata.entry_points(group=f"{PLUGIN_GROUP_PREFIX}{kind}"):
                try:
                    dist = ep.dist
                    dist_name = str(dist.metadata["Name"]) if dist is not None else "unknown"
                    version = str(dist.version) if dist is not None else "?"
                except Exception:  # a damaged distribution record: keep the entry, flag it
                    dist_name, version = "unknown", "?"
                info = PluginInfo(kind, ep.name, ep.value, dist_name, version)
                other = self._plugins[kind].get(ep.name)
                if other is not None:
                    first = other[0]
                    if (first.distribution, first.version) == (dist_name, version):
                        continue  # the same distribution listed twice (two metadata copies on the path)
                    self._conflict(
                        kind,
                        ep.name,
                        f"{kind} '{ep.name}' is registered by two distributions: "
                        f"{first.distribution} {first.version} and {dist_name} {version}",
                    )
                    continue
                self._plugins[kind][ep.name] = (info, ep)
                core = self._entries[kind].get(ep.name)
                if core is not None:
                    self._conflict(
                        kind,
                        ep.name,
                        f"{kind} '{ep.name}' of {dist_name} {version} clashes with {core.provenance} "
                        "(plug-ins cannot override a registered component)",
                    )

    def _conflict(self, kind: str, name: str, message: str) -> None:
        self._conflicts[(kind, name)] = message
        self._plugins[kind][name][0].status = f"conflict: {message}"


REGISTRY = Registry()


def register(kind: Kind, name: str, *, provenance: str | None = None) -> Callable[[T], T]:
    """Decorator registering the decorated class or function in `REGISTRY`.

    `provenance` defaults to the calling module's origin: `hsmmkit.core` for `hsmmkit` modules, else the
    top-level package.
    """
    label = provenance if provenance is not None else _caller_provenance(2)

    def wrap(obj: T) -> T:
        REGISTRY.register(kind, name, obj, provenance=label)
        return obj

    return wrap

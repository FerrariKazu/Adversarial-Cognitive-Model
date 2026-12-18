"""Plugin registry for RHAN (WP04).

Third parties (and RHAN's own built-ins) register components through
``importlib.metadata`` entry-point groups.  A broken plugin is reported and
never prevents the other plugins in the same group from loading.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

__all__ = ["GROUPS", "Plugin", "PluginLoadError", "list_plugins", "load_plugin",
           "register_builtin", "reported_errors", "clear_reported_errors"]

GROUPS = ("rhan.encoders", "rhan.geometry", "rhan.controllers", "rhan.chat",
          "rhan.datasets", "rhan.checks")

_LOG = logging.getLogger("rhan.plugins")

# name -> import target string, keyed by group
_BUILTIN: Dict[str, Dict[str, str]] = {
    "rhan.checks": {"loopmap": "rhan.geometry.checks:check_loopmap"},
}

_REPORTED: List[Dict[str, Any]] = []


class PluginLoadError(ImportError):
    """Raised when a plugin cannot be imported or resolved."""


@dataclass
class Plugin:
    group: str
    name: str
    target: str

    @property
    def value(self) -> str:  # importlib.metadata.EntryPoint compatibility
        return self.target

    def load(self) -> Any:
        try:
            module_name, attr = self.target.split(":", 1)
            module = importlib.import_module(module_name)
            return getattr(module, attr)
        except Exception as e:  # noqa: BLE001
            _report(self.group, self.name, e)
            raise PluginLoadError(
                f"plugin {self.group}:{self.name!r} ({self.target}) failed to load: {e}"
            ) from e


def _report(group: str, name: str, exc: BaseException) -> None:
    entry = {"group": group, "name": name, "error": repr(exc),
             "type": type(exc).__name__}
    _REPORTED.append(entry)
    _LOG.warning("plugin %s:%s failed to load: %s", group, name, exc)


def reported_errors() -> List[Dict[str, Any]]:
    return list(_REPORTED)


def clear_reported_errors() -> None:
    _REPORTED.clear()


def register_builtin(group: str, name: str, target: str) -> None:
    _BUILTIN.setdefault(group, {})[name] = target


def _entry_points(group: str) -> List[Any]:
    try:
        eps = md.entry_points()
    except Exception:  # noqa: BLE001
        return []
    if hasattr(eps, "select"):
        try:
            return list(eps.select(group=group))
        except Exception:  # noqa: BLE001
            return []
    # older API: dict-like
    try:
        return list(eps.get(group, []))
    except Exception:  # noqa: BLE001
        return []


def _wrap_ep(group: str, ep: Any) -> Plugin:
    # importlib.metadata.EntryPoint has .name, .value, .load()
    name = getattr(ep, "name", None)
    target = getattr(ep, "value", None) or getattr(ep, "target", None)
    if target is None:
        target = str(ep)
    p = Plugin(group=group, name=name, target=target)
    # preserve original load behaviour if available
    if hasattr(ep, "load"):
        orig_load = ep.load

        def _load() -> Any:
            try:
                return orig_load()
            except Exception as e:  # noqa: BLE001
                _report(group, name, e)
                raise PluginLoadError(
                    f"plugin {group}:{name!r} failed to load: {e}"
                ) from e

        p.load = _load  # type: ignore[assignment]
    return p


def list_plugins(group: str) -> List[Any]:
    """Return the plugins registered for *group*.

    Discovery never imports a plugin, so a broken plugin cannot make this
    function raise.  Built-ins registered in-process are included.
    """
    out: List[Any] = []
    seen: set = set()
    for ep in _entry_points(group):
        p = _wrap_ep(group, ep)
        if p.name in seen:
            continue
        seen.add(p.name)
        out.append(p)
    # built-ins (in-process registration)
    for name, target in _BUILTIN.get(group, {}).items():
        if name in seen:
            continue
        seen.add(name)
        out.append(Plugin(group=group, name=name, target=target))
    return out


def load_plugin(group: str, name: str) -> Any:
    """Load and return the plugin registered as *name* in *group*."""
    for p in list_plugins(group):
        pname = getattr(p, "name", None)
        if pname == name:
            # if it's our Plugin or wrapped, call load()
            if hasattr(p, "load"):
                try:
                    return p.load()
                except PluginLoadError:
                    raise
                except Exception as e:  # noqa: BLE001
                    _report(group, name, e)
                    raise PluginLoadError(
                        f"plugin {group}:{name!r} failed to load: {e}"
                    ) from e
            # fallback: entry point
            if hasattr(p, "load"):
                return p.load()
    raise PluginLoadError(f"plugin not found: {group}:{name!r}")

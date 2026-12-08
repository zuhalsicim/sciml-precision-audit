"""Shared package constants and lazy export helper with no third-party dependencies."""

from __future__ import annotations

import importlib
from typing import Any, Mapping

VALID_QUANTIZATION_MODES = ("weight_only", "dynamic")
AVAILABLE_PRESETS = ("esm2-8m",)


def resolve_lazy_export(
    name: str,
    package: str | None,
    module_globals: dict[str, Any],
    exports: Mapping[str, tuple[str, str]],
) -> Any:
    """Import and cache a lazily exported attribute on demand."""
    target = exports.get(name)
    if target is None:
        raise AttributeError(f"module {module_globals.get('__name__')!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, package)
    value = getattr(module, attr_name)
    module_globals[name] = value
    return value

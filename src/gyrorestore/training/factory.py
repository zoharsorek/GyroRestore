"""Build objects from config: `cls: "pkg.mod:Attr"` strings, never a name-to-class table."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any


def import_callable(path: str) -> Any:
    """Resolve "pkg.mod:Attr.sub" to the attribute.

    path: module path, a colon, then a dotted attribute path.
    Returns: the attribute.
    """
    module, _, attr = path.partition(":")
    if not attr:
        raise ValueError(f"expected 'module:attr', got {path!r}")
    obj: Any = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def build_from_cls_cfg(cfg: Mapping[str, Any], *args: Any, **extra: Any) -> Any:
    """Call `cfg["cls"]` with `args`, `extra` and every other key of `cfg` as keyword arguments.

    cfg: mapping with a "cls" string (or callable) and the constructor's keyword arguments.
    Returns: the built object.
    """
    kwargs = dict(cfg)
    ref = kwargs.pop("cls")
    return (import_callable(ref) if isinstance(ref, str) else ref)(*args, **extra, **kwargs)

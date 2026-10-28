"""Config loading: "pkg.mod[:func]" -> get_config(), plus "key.sub=value" overrides."""

from __future__ import annotations

import ast
import importlib
from typing import Any

from ml_collections import ConfigDict


def load_config(path: str) -> ConfigDict:
    """Import the module and call its config function.

    path: "pkg.mod" (calls get_config) or "pkg.mod:func".
    Returns: the ConfigDict.
    """
    module, _, func = path.partition(":")
    return getattr(importlib.import_module(module), func or "get_config")()


def apply_overrides(config: ConfigDict, overrides: list[str]) -> ConfigDict:
    """Set "a.b.0.c=value" entries; values parse as Python literals, else stay strings.

    config: the config to update in place.
    overrides: "dotted.key=value" strings; integer parts index lists.
    Returns: the updated config.
    """
    for item in overrides:
        key, _, raw = item.partition("=")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        *parents, leaf = key.split(".")
        node: Any = config
        for part in parents:
            node = node[int(part)] if part.isdigit() else node[part]
        if leaf.isdigit():
            node[int(leaf)] = value
        elif isinstance(node, ConfigDict) and leaf not in node:
            raise KeyError(f"override {key!r}: no such key (a typo would be silently ignored)")
        else:
            node[leaf] = value
    return config

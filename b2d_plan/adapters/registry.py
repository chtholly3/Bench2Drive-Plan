"""Adapter factories shared by offline cache generation and external plugins."""
from dataclasses import dataclass, field
from importlib import import_module, metadata
from pathlib import Path
from typing import Any, Callable


@dataclass
class AdapterContext:
    """Resources available when constructing an adapter for one route."""
    maps: Any
    town: str
    cache_dir: Path
    options: dict = field(default_factory=dict)


_FACTORIES = {}


def register_adapter(name):
    """Register factory(context) -> callable(record) returning a sample dict."""
    def register(factory):
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in name):
            raise ValueError(f'Invalid adapter name: {name!r}')
        if name in _FACTORIES:
            raise ValueError(f'Adapter already registered: {name}')
        _FACTORIES[name] = factory
        return factory
    return register


def load_plugins(modules=()):
    """Import explicit modules and installed b2d_plan.adapters entry points."""
    for module in modules:
        import_module(module)
    entries = metadata.entry_points()
    entries = entries.select(group='b2d_plan.adapters') if hasattr(entries, 'select') else entries.get('b2d_plan.adapters', [])
    for entry in entries:
        if entry.name not in _FACTORIES:
            register_adapter(entry.name)(entry.load())


def adapter_names():
    return sorted(_FACTORIES)


def create_adapter(name, context):
    if name not in _FACTORIES:
        raise ValueError(f'Unknown adapter {name!r}; available: {", ".join(adapter_names())}')
    return _FACTORIES[name](context)

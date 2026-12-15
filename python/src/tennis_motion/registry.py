"""Name -> component lookup, so that a config file can choose any implementation."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ComponentSpec(BaseModel):
    """How a config refers to a component: its registered name and constructor arguments."""

    model_config = ConfigDict(extra="forbid")
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def add(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._items:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self._items[name] = factory
            return factory

        return add

    def get(self, name: str) -> Callable[..., T]:
        if name not in self._items:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {', '.join(self.names())}")
        return self._items[name]

    def build(self, spec: ComponentSpec) -> T:
        return self.get(spec.name)(**spec.params)

    def names(self) -> list[str]:
        return sorted(self._items)


def load_plugins(modules: list[str]) -> None:
    """Import extra modules so that the components they register become available."""
    for m in modules:
        importlib.import_module(m)

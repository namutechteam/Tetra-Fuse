"""Registry: name-based object registration, lookup and build.

Each domain (backbones, fusions, losses, ...) creates its own Registry instance,
and implementation classes/functions are registered with a decorator at import time.
Lookup uses the spec.type string, and the instance is built from spec.kwargs.

Usage example:
    BACKBONES = Registry("backbones")

    @BACKBONES.register("dmpnn")
    class DMPNNBackbone: ...

    backbone = BACKBONES.build_with_kwargs("dmpnn", depth=3, hidden=300)
"""

from __future__ import annotations

from typing import Any, Callable, Generic, Iterable, Mapping, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Name → object mapping container.

    Why:
        To declare experiments declaratively in YAML, the code object to use must be selectable by a string
        identifier. The Registry centralizes that mapping, and
        reports the available keys when an unregistered key is used.

    Attributes:
        name: domain name used in debug messages (e.g., "backbones").
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, T] = {}

    # ------------------------------------------------------------------ register
    def register(self, key: str | None = None, *, override: bool = False) -> Callable[[T], T]:
        """Register an object in decorator form.

        Args:
            key: registration key. If None, ``obj.__name__`` is used.
            override: whether re-registering the same key is allowed (for tests). Default False.

        Returns:
            Decorator that returns the original object unchanged.
        """

        def deco(obj: T) -> T:
            k = key or getattr(obj, "__name__", None)
            if k is None:
                raise ValueError(f"Registry {self.name!r}: cannot infer the registration key.")
            if not override and k in self._items:
                raise KeyError(
                    f"Registry {self.name!r}: key {k!r} is already registered. "
                    f"Use override=True to overwrite."
                )
            self._items[k] = obj
            return obj

        return deco

    # --------------------------------------------------------------- lookup/build
    def get(self, key: str) -> T:
        """Return the registered object. Raises KeyError with the available keys if it is missing."""
        if key not in self._items:
            raise KeyError(
                f"Registry {self.name!r}: key {key!r} is not registered. "
                f"Registered keys: {sorted(self._items)}"
            )
        return self._items[key]

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def keys(self) -> Iterable[str]:
        return self._items.keys()

    def items(self) -> Iterable[tuple[str, T]]:
        return self._items.items()

    def build_with_kwargs(self, key: str, **kwargs: Any) -> Any:
        """Call the registered callable/class with kwargs to create an instance."""
        cls_or_fn = self.get(key)
        return cls_or_fn(**kwargs)

    def build(self, spec: Any) -> Any:
        """Create an instance following the spec.type / spec.kwargs convention.

        Note:
            spec may be BackboneSpec, FusionSpec, etc. with ``type: str`` + ``kwargs: dict``
            fields; any dataclass with these fields works.
        """
        type_ = getattr(spec, "type", None)
        kwargs = getattr(spec, "kwargs", None)
        if type_ is None:
            raise AttributeError(f"Registry {self.name!r}.build: spec has no 'type' field.")
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, Mapping):
            raise TypeError(f"Registry {self.name!r}.build: spec.kwargs must be a Mapping.")
        return self.build_with_kwargs(type_, **dict(kwargs))

    def __repr__(self) -> str:  # pragma: no cover
        return f"Registry(name={self.name!r}, items={sorted(self._items)})"

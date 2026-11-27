"""BACKBONES registry — looked up by BackboneSpec.type."""

from __future__ import annotations

from qadmet.core.registry import Registry

BACKBONES: Registry = Registry("backbones")

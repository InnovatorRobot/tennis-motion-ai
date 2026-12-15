"""Turns metrics into feedback, by comparing them with the expert reference."""

from .rules import Finding, compare_to_reference

__all__ = ["Finding", "compare_to_reference"]

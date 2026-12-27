"""Transit Pulse analytical engine.

Public contract:
- ``catalog()`` returns the shared-service catalog payload.
- ``analyze(params)`` returns metrics, chart, rows, note and extra for one control set.
"""

from .core import analyze, catalog

__all__ = ["analyze", "catalog"]

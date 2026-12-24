"""Give every function tool of an agent a default timeout, whichever toolset the tool comes from."""

from ._capability import ToolTimeout

__all__ = ['ToolTimeout']

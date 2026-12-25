"""CDP Browser capability: a Chrome the model drives with raw Chrome DevTools Protocol commands."""

from pydantic_ai_harness._browser_egress import (
    DEFAULT_ALLOWLIST_REACH,
    DEFAULT_RESOLVED_KINDS,
    EgressPolicy,
    EgressRequest,
    RequestKind,
)
from pydantic_ai_harness.cdp_browser._capability import CDPBrowser
from pydantic_ai_harness.cdp_browser._driver_config import CDPDriver
from pydantic_ai_harness.cdp_browser._toolset import (
    DEFAULT_ALLOWED_CDP_METHODS,
    FILE_UPLOAD_CDP_METHODS,
    AllowedDomainsFunc,
    CDPBrowserToolset,
    EgressPolicyFunc,
    OutsideUpload,
    UserDataDirFunc,
    uploads_outside,
)

__all__ = [
    'DEFAULT_ALLOWED_CDP_METHODS',
    'DEFAULT_ALLOWLIST_REACH',
    'DEFAULT_RESOLVED_KINDS',
    'FILE_UPLOAD_CDP_METHODS',
    'AllowedDomainsFunc',
    'CDPBrowser',
    'CDPBrowserToolset',
    'CDPDriver',
    'EgressPolicy',
    'EgressPolicyFunc',
    'EgressRequest',
    'OutsideUpload',
    'RequestKind',
    'UserDataDirFunc',
    'uploads_outside',
]

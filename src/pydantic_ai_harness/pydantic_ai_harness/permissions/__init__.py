"""Permission modes and rules: allow, ask before, or deny tool calls and shell commands."""

from pydantic_ai_harness.permissions._capability import (
    DEFAULT_ASK_COMMANDS,
    ApprovedBy,
    Approver,
    PermissionAction,
    PermissionDecision,
    PermissionMode,
    PermissionRequest,
    Permissions,
    RememberedApproval,
    approval_ask,
    approval_metadata,
    approved_by,
    ask_permissions,
    denial_message,
    permission_requests,
    person_only_request,
)
from pydantic_ai_harness.permissions._protected import ProtectedMatch
from pydantic_ai_harness.permissions._rules import (
    PermissionRule,
    PermissionRuleSpec,
    PermissionVerdict,
    parse_permission_rule,
    parse_permission_rules,
)

__all__ = (
    'DEFAULT_ASK_COMMANDS',
    'ApprovedBy',
    'Approver',
    'PermissionAction',
    'PermissionDecision',
    'PermissionMode',
    'PermissionRequest',
    'PermissionRule',
    'PermissionRuleSpec',
    'PermissionVerdict',
    'Permissions',
    'ProtectedMatch',
    'RememberedApproval',
    'approval_ask',
    'approval_metadata',
    'approved_by',
    'ask_permissions',
    'denial_message',
    'parse_permission_rule',
    'parse_permission_rules',
    'permission_requests',
    'person_only_request',
)

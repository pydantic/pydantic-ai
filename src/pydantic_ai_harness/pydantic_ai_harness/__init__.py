"""Capabilities for Pydantic AI agents."""

from typing import TYPE_CHECKING

from ._warn import HarnessDeprecationWarning, MCPReadOnlyNoToolsWarning

if TYPE_CHECKING:
    from ._code_tools import FOLD_INTO_CODE_MODE, NATIVE_IN_CODE_MODE
    from .absurd import AbsurdDurability
    from .adaptive_reasoning import AdaptiveReasoning
    from .advisor import Advisor
    from .agent37_sandbox import Agent37Sandbox, Agent37SandboxBackend
    from .announce_current_time import AnnounceCurrentTime
    from .announce_working_directory import AnnounceWorkingDirectory
    from .approval_reviewer import ApprovalReviewer
    from .artifact_scanning import DEFAULT_ARTIFACT_PATTERNS, ArtifactScanner
    from .ask_user import AskUser
    from .aws_lambda import AWSLambdaDurability
    from .azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend
    from .azure_durable_task import AzureDurableTaskDurability
    from .background_tools import BackgroundCallCompletion, BackgroundTools, RunningCall, RunningCalls
    from .bedrock_agentcore_sandbox import BedrockAgentCoreSandbox, BedrockAgentCoreSandboxBackend
    from .boxd_sandbox import BoxdSandbox, BoxdSandboxBackend
    from .boxlite_sandbox import BoxLiteSandbox, BoxLiteSandboxBackend
    from .browser_use import BrowserUse
    from .bubblewrap_sandbox import BubblewrappedWorkspace, BubblewrapWorkspace
    from .capability_creation import CapabilityCreation
    from .cdp_browser import (
        DEFAULT_ALLOWED_CDP_METHODS as CDP_BROWSER_DEFAULT_ALLOWED_METHODS,
        DEFAULT_ALLOWLIST_REACH,
        DEFAULT_RESOLVED_KINDS,
        CDPBrowser,
        CDPDriver,
    )
    from .code_mode import CodeMode
    from .coder import BenchmarkInstructions, Coder
    from .compaction import (
        DEFAULT_CONTEXT_WINDOW,
        ClampOversizedMessages,
        ClearToolResults,
        CompactOnRequest,
        DeduplicateFileReads,
        FallbackCompaction,
        InContextCompaction,
        PruneToolResults,
        RelevanceCompaction,
        ReportContextUsage,
        ResetCompaction,
        SlidingWindowCompaction,
        SummarizingCompaction,
        TieredCompaction,
        WarnNearLimits,
    )
    from .computer_use import ComputerUse
    from .conversation_search import ConversationSearch
    from .convert_files import ConvertFiles
    from .day_ai import DayAI
    from .daytona_sandbox import DaytonaSandbox, DaytonaSandboxBackend
    from .dbos import DBOSDurability
    from .deny_unanswered import DenyUnanswered
    from .detect_loops import DetectLoops
    from .docker_container import DockerContainer, DockerContainerBackend
    from .dynamic_output import DynamicOutput
    from .dynamic_workflow import DynamicWorkflow
    from .e2b_sandbox import E2BSandbox, E2BSandboxBackend
    from .exa import ExaAgent, ExaSearch
    from .file_system import (
        DEFAULT_TOOL_NAMES as FILE_SYSTEM_DEFAULT_TOOL_NAMES,
        FILE_SYSTEM_TOOL_NAMES,
        READ_ONLY_TOOL_NAMES,
        RIPGREP_TOOL_NAMES,
        FileSystem,
    )
    from .firecrawl import FirecrawlSearch
    from .freehand import (
        Freehand,
        FreehandEditedTranscriptPart,
        FreehandMeterPart,
        FreehandTranscriptDetailPart,
        FreehandTranscriptNotePart,
    )
    from .github import GitHub
    from .goal import Goal, GoalVerifier
    from .google_workspace import GoogleWorkspace
    from .grain import Grain
    from .guardrails import (
        GuardrailError,
        GuardrailResult,
        InputBlocked,
        InputGuardrail,
        InputGuardrailFunc,
        OutputBlocked,
        OutputGuardrail,
        OutputGuardrailFunc,
        StreamGuardrail,
        StreamGuardrailFunc,
        StreamGuardrailPart,
        ToolBlocked,
        ToolCallInfo,
        ToolGuardrail,
        ToolGuardrailFunc,
        ToolResultGuardrailFunc,
        ToolResultInfo,
    )
    from .ipython_code_mode import IPythonCodeMode
    from .keenable import KeenableSearch
    from .kubernetes_sandbox import KubernetesSandbox, KubernetesSandboxBackend
    from .label_cross_model_history import DEFAULT_CROSS_MODEL_NOTICE, LabelCrossModelHistory
    from .linear import Linear
    from .localstack import LocalStack
    from .logfire import ManagedPrompt
    from .logfire_mcp import LogfireMCP
    from .macroscope import Macroscope
    from .memory import Memory
    from .modal_sandbox import ModalSandbox, ModalSandboxBackend
    from .model_router import ModelChoice, ModelRouter
    from .notion import Notion
    from .opensandbox_sandbox import OpenSandbox, OpenSandboxBackend
    from .ordinal import Ordinal
    from .peers import Peers
    from .permissions import DEFAULT_ASK_COMMANDS, Permissions
    from .pgtask import PGTaskDurability
    from .pixeltable import Pixeltable
    from .plan_mode import DEFAULT_PLAN_MODE_INSTRUCTIONS, PlanMode, PlanModeGuard
    from .planning import Planning
    from .playwright import (
        DEFAULT_ACTION_TIMEOUT_MS as PLAYWRIGHT_DEFAULT_ACTION_TIMEOUT_MS,
        DEFAULT_MAX_CONTENT_TOKENS as PLAYWRIGHT_DEFAULT_MAX_CONTENT_TOKENS,
        DEFAULT_NAVIGATION_TIMEOUT_MS as PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT_MS,
        PlaywrightBrowser,
    )
    from .posthog import PostHog
    from .prefect import PrefectDurability
    from .prompt_injection_defender import PromptInjectionDefender
    from .pydantic_ai_docs import PydanticAIDocs
    from .pylon import Pylon
    from .refine_output import DEFAULT_REFINE_OUTPUT_INSTRUCTIONS, RefineOutput
    from .render import RenderWorkflows
    from .render_sandbox import RenderSandbox, RenderSandboxBackend
    from .repair_tool_arguments import RepairToolArguments
    from .repo_context import RepoContext
    from .report_remaining_budget import ReportRemainingBudget
    from .report_stale_files import ReportStaleFiles
    from .report_tool_errors import ReportToolErrors
    from .require_verification import (
        DEFAULT_EDIT_COMMANDS,
        DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS,
        DEFAULT_VERIFICATION_COMMANDS,
        RequireVerification,
    )
    from .researcher import DEFAULT_RESEARCHER_INSTRUCTIONS, Researcher
    from .resource_ledger import (
        HoldsResources,
        InMemoryResourceLedger,
        ReleaseFailure,
        ReleaseOutcome,
        ReleaseReport,
        ResourceEntry,
        ResourceEntryClosedError,
        ResourceHolderResolver,
        ResourceKeyConflictError,
        ResourceLedger,
        ResourceLedgerError,
        ResourceOwner,
        release_owner_resources,
        sweep_abandoned_resources,
    )
    from .shell import (
        LLM_API_KEY_ENV_PATTERNS,
        RUN_SCOPED_TOOL_NAMES,
        SHELL_TOOL_NAMES,
        Shell,
        ShellJobReports,
        ShellJobWatcher,
    )
    from .skills import Skills
    from .slack import Slack
    from .smart_search import SmartSearch
    from .smol_sandbox import SmolSandbox, SmolSandboxBackend
    from .spend_limits import SpendLimits
    from .sprites_sandbox import SpritesSandbox, SpritesSandboxBackend
    from .ssh_workspace import SSHWorkspace, SSHWorkspaceBackend
    from .stackone import StackOne
    from .step_persistence import StepPersistence
    from .sub_agents import DelegatedTask, DelegationReports, SubAgent, SubAgents
    from .system_reminders import RestateChangedInstructions, SystemReminders
    from .temporal import TemporalDurability
    from .timers import Timers
    from .tool_bridge import ToolBridge
    from .tool_budgets import ToolBudgets
    from .tool_call_judge import ToolCallJudge
    from .tool_output_limits import ToolOutputLimits
    from .trajectory_judge import TrajectoryJudge
    from .warn_on_cache_busts import WarnOnCacheBusts
    from .work_log import WorkLog
    from .wrap_up_at_limits import DEFAULT_WRAP_UP_PROMPT, WrapUpAtLimits, wrapped_up_by
    from .youdotcom import YouResearch, YouSearch

__all__ = [
    'AbsurdDurability',
    'AdaptiveReasoning',
    'Advisor',
    'Agent37Sandbox',
    'Agent37SandboxBackend',
    'AnnounceCurrentTime',
    'AnnounceWorkingDirectory',
    'ApprovalReviewer',
    'ArtifactScanner',
    'AskUser',
    'AWSLambdaDurability',
    'AzureContainerAppsSandbox',
    'AzureContainerAppsSandboxBackend',
    'AzureDurableTaskDurability',
    'BackgroundCallCompletion',
    'BackgroundTools',
    'BedrockAgentCoreSandbox',
    'BedrockAgentCoreSandboxBackend',
    'BenchmarkInstructions',
    'BoxdSandbox',
    'BoxdSandboxBackend',
    'BoxLiteSandbox',
    'BoxLiteSandboxBackend',
    'BrowserUse',
    'BubblewrappedWorkspace',
    'BubblewrapWorkspace',
    'CapabilityCreation',
    'CDPBrowser',
    'CDPDriver',
    'ClampOversizedMessages',
    'ClearToolResults',
    'CodeMode',
    'Coder',
    'CompactOnRequest',
    'ComputerUse',
    'ConversationSearch',
    'ConvertFiles',
    'DEFAULT_CROSS_MODEL_NOTICE',
    'DEFAULT_PLAN_MODE_INSTRUCTIONS',
    'DEFAULT_REFINE_OUTPUT_INSTRUCTIONS',
    'DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS',
    'DEFAULT_RESEARCHER_INSTRUCTIONS',
    'DEFAULT_WRAP_UP_PROMPT',
    'DEFAULT_ARTIFACT_PATTERNS',
    'DEFAULT_ASK_COMMANDS',
    'DEFAULT_CONTEXT_WINDOW',
    'DEFAULT_EDIT_COMMANDS',
    'DEFAULT_VERIFICATION_COMMANDS',
    'FOLD_INTO_CODE_MODE',
    'NATIVE_IN_CODE_MODE',
    'RIPGREP_TOOL_NAMES',
    'RUN_SCOPED_TOOL_NAMES',
    'CDP_BROWSER_DEFAULT_ALLOWED_METHODS',
    'DEFAULT_ALLOWLIST_REACH',
    'DEFAULT_RESOLVED_KINDS',
    'FILE_SYSTEM_DEFAULT_TOOL_NAMES',
    'PLAYWRIGHT_DEFAULT_ACTION_TIMEOUT_MS',
    'PLAYWRIGHT_DEFAULT_MAX_CONTENT_TOKENS',
    'PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT_MS',
    'DayAI',
    'DaytonaSandbox',
    'DaytonaSandboxBackend',
    'DBOSDurability',
    'DeduplicateFileReads',
    'DelegatedTask',
    'DelegationReports',
    'DenyUnanswered',
    'DetectLoops',
    'DockerContainer',
    'DockerContainerBackend',
    'DynamicOutput',
    'DynamicWorkflow',
    'E2BSandbox',
    'E2BSandboxBackend',
    'ExaAgent',
    'ExaSearch',
    'FallbackCompaction',
    'FILE_SYSTEM_TOOL_NAMES',
    'FileSystem',
    'FirecrawlSearch',
    'Freehand',
    'FreehandEditedTranscriptPart',
    'FreehandMeterPart',
    'FreehandTranscriptDetailPart',
    'FreehandTranscriptNotePart',
    'GitHub',
    'Goal',
    'GoalVerifier',
    'GoogleWorkspace',
    'Grain',
    'GuardrailError',
    'GuardrailResult',
    'HarnessDeprecationWarning',
    'HoldsResources',
    'IPythonCodeMode',
    'InContextCompaction',
    'InMemoryResourceLedger',
    'InputBlocked',
    'InputGuardrail',
    'InputGuardrailFunc',
    'KeenableSearch',
    'KubernetesSandbox',
    'KubernetesSandboxBackend',
    'LabelCrossModelHistory',
    'Linear',
    'LLM_API_KEY_ENV_PATTERNS',
    'LocalStack',
    'LogfireMCP',
    'MCPReadOnlyNoToolsWarning',
    'Macroscope',
    'ManagedPrompt',
    'Memory',
    'ModalSandbox',
    'ModalSandboxBackend',
    'ModelChoice',
    'ModelRouter',
    'Notion',
    'OpenSandbox',
    'OpenSandboxBackend',
    'Ordinal',
    'OutputBlocked',
    'OutputGuardrail',
    'OutputGuardrailFunc',
    'PGTaskDurability',
    'Peers',
    'Permissions',
    'Pixeltable',
    'PlanMode',
    'PlanModeGuard',
    'Planning',
    'PlaywrightBrowser',
    'PostHog',
    'PrefectDurability',
    'PromptInjectionDefender',
    'PruneToolResults',
    'PydanticAIDocs',
    'Pylon',
    'READ_ONLY_TOOL_NAMES',
    'RefineOutput',
    'ReleaseFailure',
    'ReleaseOutcome',
    'ReleaseReport',
    'RelevanceCompaction',
    'RenderSandbox',
    'RenderSandboxBackend',
    'RenderWorkflows',
    'RepairToolArguments',
    'ReportContextUsage',
    'ReportRemainingBudget',
    'ReportStaleFiles',
    'ReportToolErrors',
    'RepoContext',
    'RequireVerification',
    'Researcher',
    'ResetCompaction',
    'ResourceEntry',
    'ResourceEntryClosedError',
    'ResourceHolderResolver',
    'ResourceKeyConflictError',
    'ResourceLedger',
    'ResourceLedgerError',
    'ResourceOwner',
    'RestateChangedInstructions',
    'RunningCall',
    'RunningCalls',
    'Slack',
    'Timers',
    'SSHWorkspace',
    'SSHWorkspaceBackend',
    'SHELL_TOOL_NAMES',
    'Shell',
    'ShellJobReports',
    'ShellJobWatcher',
    'Skills',
    'SlidingWindowCompaction',
    'SmartSearch',
    'SmolSandbox',
    'SmolSandboxBackend',
    'SpendLimits',
    'SpritesSandbox',
    'SpritesSandboxBackend',
    'StackOne',
    'StepPersistence',
    'StreamGuardrail',
    'StreamGuardrailFunc',
    'StreamGuardrailPart',
    'SubAgent',
    'SubAgents',
    'SummarizingCompaction',
    'SystemReminders',
    'TemporalDurability',
    'TieredCompaction',
    'ToolBridge',
    'ToolBudgets',
    'ToolBlocked',
    'ToolCallInfo',
    'ToolCallJudge',
    'ToolGuardrail',
    'ToolGuardrailFunc',
    'ToolOutputLimits',
    'ToolResultGuardrailFunc',
    'ToolResultInfo',
    'TrajectoryJudge',
    'WarnNearLimits',
    'WarnOnCacheBusts',
    'WorkLog',
    'WrapUpAtLimits',
    'wrapped_up_by',
    'release_owner_resources',
    'sweep_abandoned_resources',
    'YouResearch',
    'YouSearch',
]

_LAZY_EXPORTS = {
    'AbsurdDurability': 'absurd',
    'AdaptiveReasoning': 'adaptive_reasoning',
    'Advisor': 'advisor',
    'Agent37Sandbox': 'agent37_sandbox',
    'Agent37SandboxBackend': 'agent37_sandbox',
    'AnnounceCurrentTime': 'announce_current_time',
    'AnnounceWorkingDirectory': 'announce_working_directory',
    'ApprovalReviewer': 'approval_reviewer',
    'ArtifactScanner': 'artifact_scanning',
    'AskUser': 'ask_user',
    'AWSLambdaDurability': 'aws_lambda',
    'AzureContainerAppsSandbox': 'azure_container_apps_sandbox',
    'AzureContainerAppsSandboxBackend': 'azure_container_apps_sandbox',
    'AzureDurableTaskDurability': 'azure_durable_task',
    'BackgroundCallCompletion': 'background_tools',
    'BackgroundTools': 'background_tools',
    'BedrockAgentCoreSandbox': 'bedrock_agentcore_sandbox',
    'BedrockAgentCoreSandboxBackend': 'bedrock_agentcore_sandbox',
    'BenchmarkInstructions': 'coder',
    'BoxdSandbox': 'boxd_sandbox',
    'BoxdSandboxBackend': 'boxd_sandbox',
    'BoxLiteSandbox': 'boxlite_sandbox',
    'BoxLiteSandboxBackend': 'boxlite_sandbox',
    'BrowserUse': 'browser_use',
    'BubblewrappedWorkspace': 'bubblewrap_sandbox',
    'BubblewrapWorkspace': 'bubblewrap_sandbox',
    'CapabilityCreation': 'capability_creation',
    'CDPBrowser': 'cdp_browser',
    'CDPDriver': 'cdp_browser',
    'ClampOversizedMessages': 'compaction',
    'ClearToolResults': 'compaction',
    'CodeMode': 'code_mode',
    'Coder': 'coder',
    'CompactOnRequest': 'compaction',
    'ComputerUse': 'computer_use',
    'ConversationSearch': 'conversation_search',
    'ConvertFiles': 'convert_files',
    'DayAI': 'day_ai',
    'DaytonaSandbox': 'daytona_sandbox',
    'DaytonaSandboxBackend': 'daytona_sandbox',
    'DBOSDurability': 'dbos',
    'DeduplicateFileReads': 'compaction',
    'DEFAULT_CROSS_MODEL_NOTICE': 'label_cross_model_history',
    'DEFAULT_PLAN_MODE_INSTRUCTIONS': 'plan_mode',
    'DEFAULT_REFINE_OUTPUT_INSTRUCTIONS': 'refine_output',
    'DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS': 'require_verification',
    'DEFAULT_RESEARCHER_INSTRUCTIONS': 'researcher',
    'DEFAULT_WRAP_UP_PROMPT': 'wrap_up_at_limits',
    'DEFAULT_ARTIFACT_PATTERNS': 'artifact_scanning',
    'DEFAULT_ASK_COMMANDS': 'permissions',
    'DEFAULT_CONTEXT_WINDOW': 'compaction',
    'DEFAULT_EDIT_COMMANDS': 'require_verification',
    'DEFAULT_VERIFICATION_COMMANDS': 'require_verification',
    'FOLD_INTO_CODE_MODE': '_code_tools',
    'NATIVE_IN_CODE_MODE': '_code_tools',
    'RIPGREP_TOOL_NAMES': 'file_system',
    'DEFAULT_ALLOWLIST_REACH': 'cdp_browser',
    'DEFAULT_RESOLVED_KINDS': 'cdp_browser',
    'RUN_SCOPED_TOOL_NAMES': 'shell',
    'DelegatedTask': 'sub_agents',
    'DelegationReports': 'sub_agents',
    'DenyUnanswered': 'deny_unanswered',
    'DetectLoops': 'detect_loops',
    'DockerContainer': 'docker_container',
    'DockerContainerBackend': 'docker_container',
    'DynamicOutput': 'dynamic_output',
    'DynamicWorkflow': 'dynamic_workflow',
    'E2BSandbox': 'e2b_sandbox',
    'E2BSandboxBackend': 'e2b_sandbox',
    'ExaAgent': 'exa',
    'ExaSearch': 'exa',
    'FallbackCompaction': 'compaction',
    'FILE_SYSTEM_TOOL_NAMES': 'file_system',
    'FileSystem': 'file_system',
    'FirecrawlSearch': 'firecrawl',
    'Freehand': 'freehand',
    'FreehandEditedTranscriptPart': 'freehand',
    'FreehandMeterPart': 'freehand',
    'FreehandTranscriptDetailPart': 'freehand',
    'FreehandTranscriptNotePart': 'freehand',
    'GitHub': 'github',
    'Goal': 'goal',
    'GoalVerifier': 'goal',
    'GoogleWorkspace': 'google_workspace',
    'Grain': 'grain',
    'GuardrailError': 'guardrails',
    'GuardrailResult': 'guardrails',
    'HoldsResources': 'resource_ledger',
    'InContextCompaction': 'compaction',
    'InMemoryResourceLedger': 'resource_ledger',
    'InputBlocked': 'guardrails',
    'InputGuardrail': 'guardrails',
    'InputGuardrailFunc': 'guardrails',
    'IPythonCodeMode': 'ipython_code_mode',
    'KeenableSearch': 'keenable',
    'KubernetesSandbox': 'kubernetes_sandbox',
    'KubernetesSandboxBackend': 'kubernetes_sandbox',
    'LabelCrossModelHistory': 'label_cross_model_history',
    'Linear': 'linear',
    'LLM_API_KEY_ENV_PATTERNS': 'shell',
    'LocalStack': 'localstack',
    'LogfireMCP': 'logfire_mcp',
    'Macroscope': 'macroscope',
    'ManagedPrompt': 'logfire',
    'Memory': 'memory',
    'ModalSandbox': 'modal_sandbox',
    'ModalSandboxBackend': 'modal_sandbox',
    'ModelChoice': 'model_router',
    'ModelRouter': 'model_router',
    'Notion': 'notion',
    'OpenSandbox': 'opensandbox_sandbox',
    'OpenSandboxBackend': 'opensandbox_sandbox',
    'Ordinal': 'ordinal',
    'OutputBlocked': 'guardrails',
    'OutputGuardrail': 'guardrails',
    'OutputGuardrailFunc': 'guardrails',
    'PGTaskDurability': 'pgtask',
    'Peers': 'peers',
    'Permissions': 'permissions',
    'Pixeltable': 'pixeltable',
    'PlanMode': 'plan_mode',
    'PlanModeGuard': 'plan_mode',
    'Planning': 'planning',
    'PlaywrightBrowser': 'playwright',
    'PostHog': 'posthog',
    'PrefectDurability': 'prefect',
    'PromptInjectionDefender': 'prompt_injection_defender',
    'PruneToolResults': 'compaction',
    'PydanticAIDocs': 'pydantic_ai_docs',
    'Pylon': 'pylon',
    'READ_ONLY_TOOL_NAMES': 'file_system',
    'RefineOutput': 'refine_output',
    'ReleaseFailure': 'resource_ledger',
    'ReleaseOutcome': 'resource_ledger',
    'ReleaseReport': 'resource_ledger',
    'RelevanceCompaction': 'compaction',
    'RenderSandbox': 'render_sandbox',
    'RenderSandboxBackend': 'render_sandbox',
    'RenderWorkflows': 'render',
    'RepairToolArguments': 'repair_tool_arguments',
    'RepoContext': 'repo_context',
    'ReportContextUsage': 'compaction',
    'ReportRemainingBudget': 'report_remaining_budget',
    'ReportStaleFiles': 'report_stale_files',
    'ReportToolErrors': 'report_tool_errors',
    'RequireVerification': 'require_verification',
    'Researcher': 'researcher',
    'ResetCompaction': 'compaction',
    'ResourceEntry': 'resource_ledger',
    'ResourceEntryClosedError': 'resource_ledger',
    'ResourceHolderResolver': 'resource_ledger',
    'ResourceKeyConflictError': 'resource_ledger',
    'ResourceLedger': 'resource_ledger',
    'ResourceLedgerError': 'resource_ledger',
    'ResourceOwner': 'resource_ledger',
    'RestateChangedInstructions': 'system_reminders',
    'RunningCall': 'background_tools',
    'RunningCalls': 'background_tools',
    'Slack': 'slack',
    'Timers': 'timers',
    'SHELL_TOOL_NAMES': 'shell',
    'Shell': 'shell',
    'ShellJobReports': 'shell',
    'ShellJobWatcher': 'shell',
    'Skills': 'skills',
    'SlidingWindowCompaction': 'compaction',
    'SmartSearch': 'smart_search',
    'SmolSandbox': 'smol_sandbox',
    'SmolSandboxBackend': 'smol_sandbox',
    'SpendLimits': 'spend_limits',
    'SpritesSandbox': 'sprites_sandbox',
    'SpritesSandboxBackend': 'sprites_sandbox',
    'SSHWorkspace': 'ssh_workspace',
    'SSHWorkspaceBackend': 'ssh_workspace',
    'StackOne': 'stackone',
    'StepPersistence': 'step_persistence',
    'StreamGuardrail': 'guardrails',
    'StreamGuardrailFunc': 'guardrails',
    'StreamGuardrailPart': 'guardrails',
    'SubAgent': 'sub_agents',
    'SubAgents': 'sub_agents',
    'SummarizingCompaction': 'compaction',
    'SystemReminders': 'system_reminders',
    'TemporalDurability': 'temporal',
    'TieredCompaction': 'compaction',
    'ToolBridge': 'tool_bridge',
    'ToolBudgets': 'tool_budgets',
    'ToolBlocked': 'guardrails',
    'ToolCallInfo': 'guardrails',
    'ToolCallJudge': 'tool_call_judge',
    'ToolGuardrail': 'guardrails',
    'ToolGuardrailFunc': 'guardrails',
    'ToolOutputLimits': 'tool_output_limits',
    'ToolResultGuardrailFunc': 'guardrails',
    'ToolResultInfo': 'guardrails',
    'TrajectoryJudge': 'trajectory_judge',
    'WarnNearLimits': 'compaction',
    'WarnOnCacheBusts': 'warn_on_cache_busts',
    'WorkLog': 'work_log',
    'WrapUpAtLimits': 'wrap_up_at_limits',
    'wrapped_up_by': 'wrap_up_at_limits',
    'release_owner_resources': 'resource_ledger',
    'sweep_abandoned_resources': 'resource_ledger',
    'YouResearch': 'youdotcom',
    'YouSearch': 'youdotcom',
}


# Root names for subpackage constants whose own names are ambiguous at the root.
_RENAMED_EXPORTS = {
    'CDP_BROWSER_DEFAULT_ALLOWED_METHODS': ('cdp_browser', 'DEFAULT_ALLOWED_CDP_METHODS'),
    'FILE_SYSTEM_DEFAULT_TOOL_NAMES': ('file_system', 'DEFAULT_TOOL_NAMES'),
    'PLAYWRIGHT_DEFAULT_ACTION_TIMEOUT_MS': ('playwright', 'DEFAULT_ACTION_TIMEOUT_MS'),
    'PLAYWRIGHT_DEFAULT_MAX_CONTENT_TOKENS': ('playwright', 'DEFAULT_MAX_CONTENT_TOKENS'),
    'PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT_MS': ('playwright', 'DEFAULT_NAVIGATION_TIMEOUT_MS'),
}


def __getattr__(name: str) -> object:
    module_name, attr = _RENAMED_EXPORTS.get(name) or (_LAZY_EXPORTS.get(name), name)
    if module_name is not None:
        from importlib import import_module

        module = import_module(f'.{module_name}', __name__)
        return getattr(module, attr)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

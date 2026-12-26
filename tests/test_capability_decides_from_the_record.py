"""A capability decides what text may do from the record, never from the text.

The record is a part's source, and the authority it reaches the model with is `effective_authority(part)`. A
capability that instead reads `.authority` off a source, or looks for a frame tag such as `<pyai:tool_result>` or
`<system>` in text, decides from something the text or a lower-authority author can shape. The scan in
`tests/decision_sites.py` parses core's `capabilities/`, the Harness and Pax's `builtin_plugins/`, and finds each of
those two kinds of site; `DECISION_SITES` lists them with the reason each is safe. A new site fails
`test_every_decision_site_is_classified` until it is listed with a reason, which a reviewer checks (#14489).

These are unit tests: the scan reads the library's source, so no provider request and no VCR cassette is involved.
"""

from __future__ import annotations

import pytest

from .decision_sites import (
    AUTHORITY_READ,
    CORE,
    FRAME_MATCH,
    HARNESS,
    PAX_CAPABILITIES,
    Site,
    scan_decision_site_lines,
    scan_source_lines,
)
from .manifests import Exempt, assert_classified

_BUILDS_A_WORKSPACE = (
    "the level of a workspace, not of a source: it decides how far to lower the workspace or the capability's own "
    'operator-voice text before anything is read, so a file can only lose authority by it'
)

_STATE_CEILING = (
    "lowers the authority a capability's state is stated at to the least of the capability's ceiling and each state "
    "function's declared `authority`; the levels come from the capability's configuration, never from a part's "
    'text, and can only lower what the state may do'
)

_SKILL_LISTED_AS_DATA = (
    "UNVERIFIED: picks the skills at `'user'` to list or load as framed data, from the `WorkspaceSource` "
    "`skill_source` built for each `SKILL.md` from the workspace, not from the file's text; operator skills stay in "
    'the instructions as before, and nothing is raised'
)
_OPERATOR_SKILL_KEEPS_ITS_NAME = (
    "UNVERIFIED: on a name clash, lets an `'operator'` skill keep the name over one below `'operator'`, from the "
    '`WorkspaceSource` `skill_source` built for each `SKILL.md` from the workspace; the lower one is skipped, never raised'
)
_DEFINITION_FROM_WORKSPACE = (
    "UNVERIFIED: reads a disk sub-agent definition's level from the `WorkspaceSource` it just built with "
    "`WorkspaceSource.from_workspace`: below `'operator'` it keeps the source, so the definition stays out of the "
    "instructions, and a file over the size limit is skipped; at `'none'`, unless `untrusted_agents='ask'`, "
    'the file is skipped unread with a warning; nothing is raised'
)
_DEFINITION_TIER = (
    'UNVERIFIED: reads the level of the `WorkspaceSource` `load_definitions` built for a disk sub-agent definition '
    "from the workspace, not from the file's text, to pick its tier: the precedence on a name clash, a `'user'` one "
    "listed as framed data, and a `'none'` one listed only by `list_repository_agents` and run only on a person's "
    'approval; a lower level only takes text out of the instructions, and nothing is raised'
)

_RESTATED_AT_THE_LOWER_LEVEL = (
    "builds a carried-over nested file's record: of the `WorkspaceSource` history stored and the one `authority_of` "
    "gives its path now, it keeps the lower, and skips the check for one already at `'none'`; it can only lower the "
    'record, never lift it'
)


DECISION_SITES: dict[Site, str] = {
    (CORE + 'capability.py', 'Capability._collect_state', AUTHORITY_READ): _STATE_CEILING,
    (CORE + 'capability.py', 'Capability._state_authority', AUTHORITY_READ): _STATE_CEILING,
    (CORE + 'wrapper.py', 'WrapperCapability._collect_state', AUTHORITY_READ): _STATE_CEILING,
    (CORE + '_context_state.py', 'ContextState._as_statement', AUTHORITY_READ): (
        "reads the level of the `WorkspaceSource` an `OperatorText` held in a state function's value was read from, "
        "before serializing the value drops it, and gives the statement that source only when it's below the state's "
        'authority; it can only lower what the statement may do'
    ),
    (HARNESS + 'announce_working_directory/_capability.py', 'AnnounceWorkingDirectory.for_run', AUTHORITY_READ): (
        _BUILDS_A_WORKSPACE
    ),
    (
        HARNESS + 'announce_working_directory/_capability.py',
        'AnnounceWorkingDirectory._working_directory',
        AUTHORITY_READ,
    ): (
        "leaves the workspace-reported path out of the instructions when the run's workspace, selected after `for_run`, "
        "is below `'operator'`; it can only remove text, never raise what a part may do"
    ),
    (HARNESS + 'announce_working_directory/_capability.py', 'LoadedWorkingDirectory.__call__', AUTHORITY_READ): (
        "leaves the workspace-reported path out of a deferred `FileSystem` or `Shell`'s loaded instructions below "
        "`'operator'`; it can only remove text, never raise what a part may do"
    ),
    (HARNESS + 'coder/_capability.py', '_CoderGuidance.for_run', AUTHORITY_READ): (
        "reads the run workspace's level and its configured `path_authority` zones to choose which instruction-file "
        "note `Coder` appends; the note only says files may be kept out of the instructions, so it can't raise what "
        'any file or part may do'
    ),
    (HARNESS + 'conversation_search/_source.py', 'delta_keys', AUTHORITY_READ): (
        "hashes an `InstructionDeltaPart`'s stored fields into the storage key `SqliteIndexedHistorySource` keeps; "
        'decides nothing about what the part may do'
    ),
    (HARNESS + 'memory/_capability.py', '_store_source', AUTHORITY_READ): (
        "UNVERIFIED: picks the snapshot's recorded author: the agent's earlier runs (`Memory`'s own source) when "
        "`MEMORY.md` is at `'operator'`, its `WorkspaceSource` below it. It builds the record, which "
        '`effective_authority` then applies, and never raises what the file may do'
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext.for_run', AUTHORITY_READ): _BUILDS_A_WORKSPACE,
    (HARNESS + 'repo_context/_capability.py', 'RepoContext._autoload', AUTHORITY_READ): (
        "UNVERIFIED: loads an instruction file into the operator's instructions only when its path is at "
        "`'operator'` in the workspace when it is read; the level comes from `authority_of`, as a `WorkspaceSource` "
        "would record it, not from the file's text (#18167 moves this onto one workspace primitive)"
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext._state_autoloaded', AUTHORITY_READ): (
        "caps an autoloaded file's `WorkspaceSource`, looked up after the read, at the level the file was read at, "
        "below `'operator'` on this path; the level comes from `authority_of`, not from the file's text, and it can "
        'only lower the record, never lift it'
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext._inventory_loaded_files', AUTHORITY_READ): (
        'UNVERIFIED: lists the files `before_run` loads, by the same path level, so the label list matches what '
        'was loaded'
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext._reconcile_stated_files', AUTHORITY_READ): (
        _RESTATED_AT_THE_LOWER_LEVEL
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext._reconcile_stated_files#2', AUTHORITY_READ): (
        _RESTATED_AT_THE_LOWER_LEVEL
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext._reconcile_stated_files#3', AUTHORITY_READ): (
        _RESTATED_AT_THE_LOWER_LEVEL
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext._surface', AUTHORITY_READ): (
        "points at a nested file stated under a digest key when its `WorkspaceSource` is below `'operator'`, where "
        "the description that names its directory can't carry repository text; the pointer sends the path as data, "
        'so it can only lower what the file may do'
    ),
    (HARNESS + 'repo_context/_capability.py', '_noted_before_state', AUTHORITY_READ): (
        'picks which text a note an earlier version left for an unchanged nested file holds, the walk-up rendering at '
        "`'operator'` or the raw contents below it, only on the replay path of a run recorded before keyed state; it "
        "decides whether to skip a workspace call, and the level comes from the workspace's `WorkspaceSource`"
    ),
    (HARNESS + 'repo_context/_capability.py', '_lower_source', AUTHORITY_READ): (
        "UNVERIFIED: builds a nested file's record: of the `WorkspaceSource`s for the path it was found by and the "
        'file a link resolves to, it keeps the lower, so a link can only lower the record, never lift it'
    ),
    (HARNESS + 'report_stale_files/_capability.py', 'ReportStaleFiles._statement', AUTHORITY_READ): (
        "records the least trusted of the stale files' `WorkspaceSource`s as the statement's source: it chooses "
        'the record, and can only lower it'
    ),
    (HARNESS + 'report_stale_files/_capability.py', '_render', FRAME_MATCH): (
        "keeps a path that looks like a framework frame out of the statement's operator-voice text, counting it "
        'instead: a filter that only removes text, never a decision that grants anything'
    ),
    (HARNESS + 'skills/_capability.py', 'Skills.for_run', AUTHORITY_READ): _SKILL_LISTED_AS_DATA,
    (HARNESS + 'skills/_capability.py', 'Skills._untrusted_skills', AUTHORITY_READ): _SKILL_LISTED_AS_DATA,
    (HARNESS + 'skills/_capability.py', '_lowered', AUTHORITY_READ): (
        'UNVERIFIED: keeps the skills whose `SKILL.md` `WorkspaceSource`, built from the workspace with `skill_source`, '
        "is below `'operator'`, so they are lowered or framed as data; it can only take a skill out of the operator's voice"
    ),
    (HARNESS + 'skills/_loader.py', 'settle_name_clash', AUTHORITY_READ): _OPERATOR_SKILL_KEEPS_ITS_NAME,
    (HARNESS + 'skills/_loader.py', 'settle_name_clash#2', AUTHORITY_READ): _OPERATOR_SKILL_KEEPS_ITS_NAME,
    (HARNESS + 'sub_agents/_disk.py', '_read_definition_file', AUTHORITY_READ): _DEFINITION_FROM_WORKSPACE,
    (HARNESS + 'sub_agents/_disk.py', '_read_definition_file#2', AUTHORITY_READ): _DEFINITION_FROM_WORKSPACE,
    (HARNESS + 'sub_agents/_capability.py', '_authority', AUTHORITY_READ): _DEFINITION_TIER,
    (HARNESS + 'sub_agents/_capability.py', 'SubAgents._list_lowered', AUTHORITY_READ): _DEFINITION_TIER,
    (HARNESS + 'sub_agents/_toolset.py', '_with_parent_authority', AUTHORITY_READ): _BUILDS_A_WORKSPACE,
    (PAX_CAPABILITIES + 'coder_skill_commands.py', 'SkillCommands._source', AUTHORITY_READ): (
        "UNVERIFIED: loads a skill as the user's own only when the `WorkspaceSource` it just built for the skill's "
        "path is at `'operator'`; the level comes from the workspace, not from the file's text"
    ),
    (PAX_CAPABILITIES + 'repo_context.py', '_InstructionFileSentences.for_run', AUTHORITY_READ): _BUILDS_A_WORKSPACE,
    (PAX_CAPABILITIES + 'repo_context.py', 'RepoContextPlugin.on_turn_end', AUTHORITY_READ): (
        "only sets the status row's `AGENTS.md updated` notice from the `InstructionDeltaPart` the run added; "
        'nothing the model sees or may do depends on it'
    ),
    (PAX_CAPABILITIES + 'sandbox/__init__.py', '_ConversationSandbox.before_run', AUTHORITY_READ): (
        "compares the run workspace's level with the trust the sandbox is held to, and fails the run when the "
        'sandbox was lowered since; it can only stop a run, never raise a level'
    ),
}
"""Every site the scan finds in capability code, with the reason it is safe, which a reviewer can check.

A reason says what the read decides and why the text can't move it. Start it with `KNOWN: <issue>` for a site that
decides from the text, and with `UNVERIFIED: <why>` for one listed before a maintainer confirmed its reason:
both are debts, not approvals.
"""


def test_every_decision_site_is_classified():
    sites = scan_decision_site_lines()
    described = {site: f'{site[0]}:{line} {site[1]} {site[2]}' for site, line in sites.items()}
    unlisted = sorted(described[site] for site in sites.keys() - DECISION_SITES.keys())
    assert not unlisted, (
        'Decide from `effective_authority(part)`, or add each site to `DECISION_SITES` with its reason:\n'
        + '\n'.join(unlisted)
    )
    assert_classified(
        sites,
        {site: Exempt(reason) for site, reason in DECISION_SITES.items()},
        complete_walk=True,
        table_name='DECISION_SITES',
    )


_BROKEN_CAPABILITY = """
from pydantic_ai.capabilities import AbstractCapability

class TrustsOperatorFiles(AbstractCapability[None]):
    async def before_model_request(self, ctx, request_context):
        for part in ctx.messages[-1].parts:
            if part.source.authority == 'operator':
                self.follow(part.content)
        return request_context
"""


def test_a_capability_that_reads_authority_off_a_source_is_a_site():
    """The shape the check exists for: a capability that trusts a part because its source says `'operator'`."""
    assert scan_source_lines('m.py', _BROKEN_CAPABILITY) == {
        ('m.py', 'TrustsOperatorFiles.before_model_request', AUTHORITY_READ): 7
    }


@pytest.mark.parametrize(
    'source, expected',
    [
        ("def f(part):\n    return part.source.authority == 'operator'", {('m.py', 'f', AUTHORITY_READ)}),
        ("def f(source):\n    return getattr(source, 'authority')", {('m.py', 'f', AUTHORITY_READ)}),
        ('class C:\n    def f(self):\n        return self.authority', set[Site]()),
        ('def f(part):\n    return effective_authority(part)', set[Site]()),
        ("def f(text):\n    return '<pyai:tool_result' in text", {('m.py', 'f', FRAME_MATCH)}),
        ("def f(text):\n    return text.startswith('<system>')", {('m.py', 'f', FRAME_MATCH)}),
        ("def f(text):\n    return re.search(r'<\\s*system', text)", {('m.py', 'f', FRAME_MATCH)}),
        (
            'from pydantic_ai._framing import TOOL_RESULT_TAG\n_TAGS = (TOOL_RESULT_TAG,)\n'
            'def f(text):\n    return any(tag in text for tag in _TAGS)',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            'def f(text):\n    opening, closing = frame_tags(TOOL_RESULT_TAG)\n    return text.startswith(opening)',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            "def f(text):\n    _, *tags = ('x', '<system>')\n    return any(t in text for t in tags)",
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            'from pydantic_ai._framing import resembles_frame as has_frame\ndef f(text):\n    return has_frame(text)',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        ("class C:\n    def f(self):\n        return getattr(self, 'authority')", set[Site]()),
        ('def f(text):\n    return resembles_frame(text)', {('m.py', 'f', FRAME_MATCH)}),
        (
            'from pydantic_ai._framing import TOOL_RESULT_TAG\ndef f(text):\n    return TOOL_RESULT_TAG in text',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            "_TAG = register_tag('note')\ndef f(text):\n    return text.find(open_tag(_TAG)) >= 0",
            {('m.py', 'f', FRAME_MATCH)},
        ),
        ("_TAG = register_tag('note')\ndef f(text):\n    return _TAG in text", {('m.py', 'f', FRAME_MATCH)}),
        ("_TAG: Final = register_tag('note')\ndef f(text):\n    return _TAG in text", {('m.py', 'f', FRAME_MATCH)}),
        ("_OPEN = '<pyai:tool_result'\ndef f(text):\n    return _OPEN in text", {('m.py', 'f', FRAME_MATCH)}),
        (
            'def f(text):\n    opener = open_tag(TOOL_RESULT_TAG)\n    return opener in text',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            'from pydantic_ai import _framing\ndef f(text):\n    return _framing.TOOL_RESULT_TAG in text',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            'from pydantic_ai import _framing\nTAG = _framing.TOOL_RESULT_TAG\ndef f(text):\n    return TAG in text',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            'import pydantic_ai.framing as fr\ndef f(text):\n    return text.startswith(fr.SYSTEM_TAG)',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            "_OPENERS = ('<pyai:tool_result', '<system>')\ndef f(text):\n    return text.startswith(_OPENERS)",
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            "_OPENERS = ['<pyai:tool_result', '<system>']\ndef f(text):\n    return any(t in text for t in _OPENERS)",
            {('m.py', 'f', FRAME_MATCH)},
        ),
        ("def f(text):\n    return re.search(pattern='<system', string=text)", {('m.py', 'f', FRAME_MATCH)}),
        (
            "from re import search as find\ndef f(text):\n    return find('<pyai:', text)",
            {('m.py', 'f', FRAME_MATCH)},
        ),
        ("import re as regex\ndef f(text):\n    return regex.sub('<system>', '', text)", {('m.py', 'f', FRAME_MATCH)}),
        ("def f(text):\n    return text.replace('<system>', '')", {('m.py', 'f', FRAME_MATCH)}),
        (
            "def f(text):\n    match text:\n        case '<system>':\n            return 1\n    return 0",
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            'class C:\n    def __post_init__(self):\n        self._opener = open_tag(TOOL_RESULT_TAG)\n'
            '    def f(self, text):\n        return self._opener in text',
            {('m.py', 'C.f', FRAME_MATCH)},
        ),
        # Not sites: an assignment's receiver isn't a tag, nor is a subscript's key.
        (
            'class C:\n    def __post_init__(self):\n        self._opener = open_tag(TOOL_RESULT_TAG)\n'
            '    def f(self, n):\n        return self.limit > n',
            set[Site](),
        ),
        ("cache[key] = '<system>'\ndef f(k):\n    return key == k", set[Site]()),
        # Not sites: building a frame, a docstring that names a tag, and a tag-like name not from framing.
        ("_TAG = register_tag('note')\ndef f(text):\n    return wrap(_TAG, text)", set[Site]()),
        ('def f():\n    """Wraps it in `<pyai:data>`."""\n    return 1', set[Site]()),
        ("_IMAGE_TAG = 'v1'\ndef f(image):\n    return image == _IMAGE_TAG", set[Site]()),
        ('def f(source, name):\n    return getattr(source, name), handlers[0]()', set[Site]()),
    ],
)
def test_the_scan_detects(source: str, expected: set[Site]):
    assert set(scan_source_lines('m.py', source)) == expected


_CORE_MODULE = 'pydantic_ai_slim/pydantic_ai/capabilities/m.py'


@pytest.mark.parametrize(
    'path, source, expected',
    [
        (
            _CORE_MODULE,
            'from .._framing import TOOL_RESULT_TAG\ndef f(text):\n    return TOOL_RESULT_TAG in text',
            {(_CORE_MODULE, 'f', FRAME_MATCH)},
        ),
        (
            _CORE_MODULE,
            'from .. import _framing\ndef f(text):\n    return _framing.TOOL_RESULT_TAG in text',
            {(_CORE_MODULE, 'f', FRAME_MATCH)},
        ),
        (
            _CORE_MODULE,
            'from .._framing import resembles_frame as has_frame\ndef f(text):\n    return has_frame(text)',
            {(_CORE_MODULE, 'f', FRAME_MATCH)},
        ),
        # Pax has its own `framing` module, which a relative import outside core reaches instead.
        (
            'src/pydantic_ai_pax/pydantic_ai_pax/builtin_plugins/web/m.py',
            'from .framing import PAGE_TAG\ndef f(text):\n    return PAGE_TAG in text',
            set[Site](),
        ),
    ],
)
def test_the_scan_resolves_relative_imports(path: str, source: str, expected: set[Site]):
    """Core's capabilities import framing relatively, as `from .._framing import ...` or `from .. import _framing`."""
    assert set(scan_source_lines(path, source)) == expected

from pathlib import Path


def sub(path: str, old: str, new: str) -> None:
    p = Path(path)
    s = p.read_text()
    assert s.count(old) == 1, old
    p.write_text(s.replace(old, new))


C = 'src/pydantic_ai_harness/pydantic_ai_harness/playwright/_capability.py'
sub(C, 'from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs, WrapRunHandler\n',
    'from pydantic_ai.capabilities import AbstractCapability, RawToolArgs, ValidatedToolArgs, WrapRunHandler\n')
sub(C, '''    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Bind a held browser call to the tab and origin it would act on, and refuse it once approved if they moved.

        The held call's metadata gets `browser_target`, its `tab` index and `origin`, for the approval prompt.
        `navigate` names its own target, so it is not bound.
        """
        if tool_def.toolset_id != self._toolset.id or tool_def.name == 'navigate':
            return await handler(args)
        if ctx.tool_call_approved:
            token = approved_target.set(self._held.pop(call.tool_call_id, None))
            try:
                return await handler(args)
            finally:
                approved_target.reset(token)
        try:
            return await handler(args)
        except ApprovalRequired as held:
            target = self._held[call.tool_call_id] = self._session.approval_target()
            held.metadata = {**(held.metadata or {}), 'browser_target': {'tab': target.tab, 'origin': target.origin}}
            raise
''', '''    def _binds(self, tool_def: ToolDefinition) -> bool:
        """Whether an approval of this call is bound to its page: a browser tool other than `navigate`, which names its own."""
        return tool_def.toolset_id == self._toolset.id and tool_def.name != 'navigate'

    async def before_tool_validate(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        """Note the page a browser call would act on, before any hook or `requires_approval` can hold it."""
        if self._binds(tool_def) and not ctx.tool_call_approved:
            self._held[call.tool_call_id] = self._session.approval_target()
        return args

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Refuse an approved browser call if its tab or origin moved since it was held.

        A call held here gets `browser_target`, its `tab` index and `origin`, in its metadata for the approval prompt.
        """
        if not self._binds(tool_def):
            return await handler(args)
        if ctx.tool_call_approved:
            token = approved_target.set(self._held.pop(call.tool_call_id, None))
            try:
                return await handler(args)
            finally:
                approved_target.reset(token)
        try:
            result = await handler(args)
        except ApprovalRequired as held:
            target = self._held[call.tool_call_id] = self._session.approval_target()
            held.metadata = {**(held.metadata or {}), 'browser_target': {'tab': target.tab, 'origin': target.origin}}
            raise
        self._held.pop(call.tool_call_id, None)
        return result
''')

T = 'tests/harness/playwright/test_playwright.py'
sub(T, '''    @pytest.mark.parametrize('moved_to', [None, 'https://elsewhere.example/'])
    async def test_approved_call_runs_only_on_the_page_it_was_held_on(
        self, monkeypatch: pytest.MonkeyPatch, moved_to: str | None
    ) -> None:''', '''    @pytest.mark.parametrize('moved_to', [None, 'https://elsewhere.example/'])
    @pytest.mark.parametrize('stage', ['after_tool_validate', 'before_tool_execute'])
    async def test_approved_call_runs_only_on_the_page_it_was_held_on(
        self, monkeypatch: pytest.MonkeyPatch, moved_to: str | None, stage: str
    ) -> None:''')
sub(T, '''        @hooks.on.before_tool_execute
        async def hold(
            ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            if call.tool_name == 'type_text' and not ctx.tool_call_approved:
                raise ApprovalRequired({'reason': 'types text'})
            return args

        async def approve(''', '''        async def hold(
            ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            if call.tool_name == 'type_text' and not ctx.tool_call_approved:
                raise ApprovalRequired({'reason': 'types text'})
            return args

        getattr(hooks.on, stage)(hold)

        async def approve(''')
sub(T, '''        assert held == [{'held': {'reason': 'types text', 'browser_target': {'tab': 0, 'origin': 'https://example.com'}}}]
''', '''        # Only a hold at execution reaches the browser's own hook, which names the page for the prompt.
        target = {'browser_target': {'tab': 0, 'origin': 'https://example.com'}} if stage == 'before_tool_execute' else {}
        assert held == [{'held': {'reason': 'types text', **target}}]
''')

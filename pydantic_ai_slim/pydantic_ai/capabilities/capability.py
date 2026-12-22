from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from functools import partial
from typing import Any, Literal, overload

from pydantic.json_schema import GenerateJsonSchema

from pydantic_ai._instructions import (
    AgentInstructions,
    InstructionFunc,
    SourcedInstruction,
    normalize_instructions,
    validate_instruction_id_segment,
    validate_instruction_name,
)
from pydantic_ai._run_context import AgentDepsT, RunContext
from pydantic_ai._utils import await_maybe
from pydantic_ai.capabilities._context_state import (
    ContextState,
    StateDecorator,
    StateFuncT,
    add_state_function,
)
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
    CapabilityDescription,
    _state_context,  # pyright: ignore[reportPrivateUsage]
    _StateSource,  # pyright: ignore[reportPrivateUsage]
    merged_state,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    CapabilityInstructionSource,
    InstructionChangePolicy,
    InstructionId,
    InstructionPart,
    PendingMessagePlacement,
    StructuredContent,
    ToolKind,
    ToolKindLike,
    ToolPartKind,
    ToolUIVisibility,
    _lower_authority,  # pyright: ignore[reportPrivateUsage]
    _tool_kind_id,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.tools import (
    ArgsValidatorFunc,
    DocstringFormat,
    GenerateToolJsonSchema,
    KindArgsT,
    KindContentT,
    KindedToolDecorator,
    KindedToolPlainDecorator,
    Tool,
    ToolAnnotations,
    ToolFuncContext,
    ToolFuncEither,
    ToolFuncPlain,
    ToolParams,
    ToolPrepareFunc,
)
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, FunctionToolset
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.combined import CombinedToolset


@dataclass(init=False)
class Capability(AbstractCapability[AgentDepsT]):
    """Convenience capability for bundling instructions, tools, and toolsets without subclassing.

    This groups related instructions, descriptions, function tools, and toolsets under
    a capability identity. Instructions passed via `instructions=` are available through
    `get_instructions()`;
    [`instructions`][pydantic_ai.capabilities.Capability.instructions] is the decorator
    for registering instruction functions, and [`state`][pydantic_ai.capabilities.Capability.state]
    the one for registering state functions. The constructor accepts static or callable
    `description=` values. For model settings, lifecycle hooks, native tools, wrapper
    toolsets, or custom per-run logic, subclass
    [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability].
    """

    _: KW_ONLY

    toolsets: Sequence[AgentToolset[AgentDepsT]] = ()
    """Toolsets to register with the agent. Combined via [`CombinedToolset`][pydantic_ai.toolsets.CombinedToolset] when more than one is provided."""

    tools: Sequence[Tool[AgentDepsT] | ToolFuncEither[AgentDepsT, ...]] = ()
    """Function tools to register with the agent."""

    description: str | None = None
    """Static description mirrored on the instance.

    The constructor also accepts callable descriptions, stored internally and returned
    from `get_description()`.
    """

    _function_toolset: FunctionToolset[AgentDepsT] = field(init=False, repr=False)
    _instructions: list[SourcedInstruction[AgentDepsT]] = field(init=False, repr=False, default_factory=lambda: [])
    _description: CapabilityDescription[AgentDepsT] | None = field(init=False, repr=False, default=None)
    _state: dict[str, ContextState[AgentDepsT]] = field(init=False, repr=False, default_factory=lambda: {})

    def __init__(
        self,
        *,
        instructions: AgentInstructions[AgentDepsT] | None = None,
        toolsets: Sequence[AgentToolset[AgentDepsT]] | None = None,
        tools: Sequence[Tool[AgentDepsT] | ToolFuncEither[AgentDepsT, ...]] = (),
        id: str | None = None,
        description: CapabilityDescription[AgentDepsT] | None = None,
        defer_loading: bool = False,
        model_loadable: bool = True,
    ) -> None:
        """Build a capability from instructions, tools, toolsets, and an optional description.

        Args:
            instructions: Static instructions and/or instruction function(s), available via
                `get_instructions()`. Pass an [`InstructionPart`][pydantic_ai.messages.InstructionPart]
                to declare a part's [`name`][pydantic_ai.messages.InstructionPart.name] or mark it
                [`dynamic`][pydantic_ai.messages.InstructionPart.dynamic]. Register more with the
                [`instructions`][pydantic_ai.capabilities.Capability.instructions] decorator.
            toolsets: Toolsets to register with the agent.
            tools: Function tools to register with the agent.
            id: Stable identifier for the capability. Required when `defer_loading=True`, so the
                model's `load_capability` call can reference it.
            description: Static string or callable description, returned from `get_description()`.
                For a deferred capability it is shown to the model so it can decide whether to load it.
            defer_loading: When `True`, the capability's tools and instructions stay hidden until the
                model loads it on demand via the `load_capability` tool; requires `id`.
            model_loadable: With `defer_loading=True`, whether the model can load the capability itself. With
                `False`, only application code can, with `ctx.load_capability()`; it requires `defer_loading=True`.
                See [`AbstractCapability.model_loadable`][pydantic_ai.capabilities.AbstractCapability.model_loadable].

        Raises:
            UserError: If `model_loadable=False` is passed without `defer_loading=True`.
        """
        if not model_loadable and not defer_loading:
            raise UserError(
                '`model_loadable=False` only applies to a deferred capability, so it requires `defer_loading=True`: '
                'without it, the capability would be active from the start of every run.'
            )
        resolved_toolsets: tuple[AgentToolset[AgentDepsT], ...]
        if toolsets is not None:
            resolved_toolsets = tuple(toolsets)
        else:
            resolved_toolsets = ()
        if id is not None:
            validate_instruction_id_segment(id, kind='Capability id')
        self.id = id
        self.description = description if isinstance(description, str) else None
        self._description = description
        self.defer_loading = defer_loading
        self.model_loadable = model_loadable
        self.toolsets = resolved_toolsets
        self.tools = tools
        # Stamp the capability's `id` onto its contributed function toolset so it can be used with
        # durable execution, which wraps leaf toolsets by `id` at construction time (see
        # `docs/capabilities/`). User-provided `toolsets=` keep their own ids and are never overwritten.
        self._function_toolset = FunctionToolset[AgentDepsT](tools, id=id)
        self._instructions = [
            self._attribute_instruction(instruction) for instruction in normalize_instructions(instructions)
        ]
        self._state = {}

    @classmethod
    def get_serialization_name(cls) -> str | None:
        # Not spec-constructible: holds function tools, instructions, and callable
        # descriptions that don't round-trip through YAML/JSON. Matches the other
        # non-serializable capabilities (`Hooks`, `PrefixTools`, `WrapperCapability`, ...).
        return None

    def get_description(self) -> CapabilityDescription[AgentDepsT] | None:
        return self._description

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return [sourced.instruction for sourced in self._instructions] or None

    def _collect_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        if type(self).get_instructions is not Capability.get_instructions:
            # A subclass computes its own instructions, so there are no declared names to resolve.
            return super()._collect_instructions()
        return list(self._instructions)

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        # Numbered over `self.toolsets` alone, so whether `tools=` happens to be populated when
        # this is called doesn't shift the ids of the callables the user passed.
        leaves: list[AbstractToolset[AgentDepsT]] = [
            ts
            if isinstance(ts, AbstractToolset)
            else DynamicToolset[AgentDepsT](toolset_func=ts, id=self._toolset_id(index))
            for index, ts in enumerate(self.toolsets)
        ]
        materialized: list[AbstractToolset[AgentDepsT]] = (
            [self._function_toolset, *leaves] if self._function_toolset.tools else leaves
        )

        if not materialized:
            # Return the live (currently-empty) function toolset rather than `None` so tools
            # registered after construction via `@tool`/`@tool_plain` still surface: the agent
            # wires in this reference once, and `None` would drop it and hide late additions.
            return self._function_toolset
        if len(materialized) == 1:
            return materialized[0]
        return CombinedToolset[AgentDepsT](materialized)

    def _empty_own_toolset(self) -> AbstractToolset[AgentDepsT] | None:
        """The function toolset `get_toolset` hands over when it is the only one and holds no tools yet.

        `None` once this capability has other toolsets or its own function toolset has tools. A toolset returned here
        contributes nothing right now, so it is told apart from any other toolset, which may add tools later.
        """
        if self.toolsets or self._function_toolset.tools:
            return None
        return self._function_toolset

    def _toolset_id(self, index: int) -> str | None:
        """The `id` for the leaf toolset this capability builds around the callable at `index`.

        Durable execution identifies a leaf toolset by `id`, so a capability the user named has to
        pass that name down or the toolset it contributes stays anonymous and unusable there
        (#7274). One capability can contribute several leaves, though -- `tools=` builds a
        `FunctionToolset` that already took the bare `id` -- so the position within this
        capability's own arguments distinguishes them. That position is stable because it is the
        order the user wrote in `toolsets=`, not an order the run happened to compose, and not one
        that shifts when a `@tool` is registered later.

        Pass a `DynamicToolset` with its own `id` instead of a bare callable to name one yourself.
        """
        return None if self.id is None else f'{self.id}_{index}'

    @overload
    def tool_plain(self, func: ToolFuncPlain[ToolParams], /) -> ToolFuncPlain[ToolParams]: ...

    @overload
    def tool_plain(
        self,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        retries: int | None = None,
        prepare: ToolPrepareFunc[AgentDepsT] | None = None,
        args_validator: ArgsValidatorFunc[AgentDepsT, ...] | None = None,
        docstring_format: DocstringFormat = 'auto',
        require_parameter_descriptions: bool = False,
        schema_generator: type[GenerateJsonSchema] = GenerateToolJsonSchema,
        strict: bool | None = None,
        sequential: bool = False,
        requires_approval: bool = False,
        metadata: dict[str, Any] | None = None,
        tool_kind: ToolKind[KindArgsT, KindContentT],
        annotations: ToolAnnotations | None = None,
        timeout: float | None = None,
        durable: bool | None = None,
        ui_visibility: ToolUIVisibility | None = None,
        defer_loading: bool = False,
        include_return_schema: bool | None = None,
    ) -> KindedToolPlainDecorator[KindArgsT, KindContentT]: ...

    @overload
    def tool_plain(
        self,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        retries: int | None = None,
        prepare: ToolPrepareFunc[AgentDepsT] | None = None,
        args_validator: ArgsValidatorFunc[AgentDepsT, ToolParams] | None = None,
        docstring_format: DocstringFormat = 'auto',
        require_parameter_descriptions: bool = False,
        schema_generator: type[GenerateJsonSchema] = GenerateToolJsonSchema,
        strict: bool | None = None,
        sequential: bool = False,
        requires_approval: bool = False,
        metadata: dict[str, Any] | None = None,
        tool_kind: ToolPartKind | None = None,
        annotations: ToolAnnotations | None = None,
        timeout: float | None = None,
        durable: bool | None = None,
        ui_visibility: ToolUIVisibility | None = None,
        defer_loading: bool = False,
        include_return_schema: bool | None = None,
    ) -> Callable[[ToolFuncPlain[ToolParams]], ToolFuncPlain[ToolParams]]: ...

    def tool_plain(
        self,
        func: ToolFuncPlain[ToolParams] | None = None,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        retries: int | None = None,
        prepare: ToolPrepareFunc[AgentDepsT] | None = None,
        args_validator: ArgsValidatorFunc[AgentDepsT, ToolParams] | None = None,
        docstring_format: DocstringFormat = 'auto',
        require_parameter_descriptions: bool = False,
        schema_generator: type[GenerateJsonSchema] = GenerateToolJsonSchema,
        strict: bool | None = None,
        sequential: bool = False,
        requires_approval: bool = False,
        metadata: dict[str, Any] | None = None,
        tool_kind: ToolKindLike | None = None,
        annotations: ToolAnnotations | None = None,
        timeout: float | None = None,
        durable: bool | None = None,
        ui_visibility: ToolUIVisibility | None = None,
        defer_loading: bool = False,
        include_return_schema: bool | None = None,
    ) -> Any:
        """Decorator to register a plain (no-[`RunContext`][pydantic_ai.tools.RunContext]) function tool on this capability.

        Mirrors [`Agent.tool_plain`][pydantic_ai.agent.Agent.tool_plain]: the tool is added to this
        capability's function toolset and registered with the agent whenever the capability is active.
        """
        decorator = self._function_toolset.tool_plain(
            name=name,
            description=description,
            retries=retries,
            prepare=prepare,
            args_validator=args_validator,
            docstring_format=docstring_format,
            require_parameter_descriptions=require_parameter_descriptions,
            schema_generator=schema_generator,
            strict=strict,
            sequential=sequential,
            requires_approval=requires_approval,
            metadata=metadata,
            tool_kind=_tool_kind_id(tool_kind),
            annotations=annotations,
            timeout=timeout,
            durable=durable,
            ui_visibility=ui_visibility,
            defer_loading=defer_loading,
            include_return_schema=include_return_schema,
        )
        return decorator if func is None else decorator(func)

    @overload
    def tool(self, func: ToolFuncContext[AgentDepsT, ToolParams], /) -> ToolFuncContext[AgentDepsT, ToolParams]: ...

    @overload
    def tool(
        self,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        retries: int | None = None,
        prepare: ToolPrepareFunc[AgentDepsT] | None = None,
        args_validator: ArgsValidatorFunc[AgentDepsT, ...] | None = None,
        docstring_format: DocstringFormat = 'auto',
        require_parameter_descriptions: bool = False,
        schema_generator: type[GenerateJsonSchema] = GenerateToolJsonSchema,
        strict: bool | None = None,
        sequential: bool = False,
        requires_approval: bool = False,
        metadata: dict[str, Any] | None = None,
        tool_kind: ToolKind[KindArgsT, KindContentT],
        annotations: ToolAnnotations | None = None,
        timeout: float | None = None,
        durable: bool | None = None,
        ui_visibility: ToolUIVisibility | None = None,
        defer_loading: bool = False,
        include_return_schema: bool | None = None,
    ) -> KindedToolDecorator[AgentDepsT, KindArgsT, KindContentT]: ...

    @overload
    def tool(
        self,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        retries: int | None = None,
        prepare: ToolPrepareFunc[AgentDepsT] | None = None,
        args_validator: ArgsValidatorFunc[AgentDepsT, ToolParams] | None = None,
        docstring_format: DocstringFormat = 'auto',
        require_parameter_descriptions: bool = False,
        schema_generator: type[GenerateJsonSchema] = GenerateToolJsonSchema,
        strict: bool | None = None,
        sequential: bool = False,
        requires_approval: bool = False,
        metadata: dict[str, Any] | None = None,
        tool_kind: ToolPartKind | None = None,
        annotations: ToolAnnotations | None = None,
        timeout: float | None = None,
        durable: bool | None = None,
        ui_visibility: ToolUIVisibility | None = None,
        defer_loading: bool = False,
        include_return_schema: bool | None = None,
    ) -> Callable[[ToolFuncContext[AgentDepsT, ToolParams]], ToolFuncContext[AgentDepsT, ToolParams]]: ...

    def tool(
        self,
        func: ToolFuncContext[AgentDepsT, ToolParams] | None = None,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        retries: int | None = None,
        prepare: ToolPrepareFunc[AgentDepsT] | None = None,
        args_validator: ArgsValidatorFunc[AgentDepsT, ToolParams] | None = None,
        docstring_format: DocstringFormat = 'auto',
        require_parameter_descriptions: bool = False,
        schema_generator: type[GenerateJsonSchema] = GenerateToolJsonSchema,
        strict: bool | None = None,
        sequential: bool = False,
        requires_approval: bool = False,
        metadata: dict[str, Any] | None = None,
        tool_kind: ToolKindLike | None = None,
        annotations: ToolAnnotations | None = None,
        timeout: float | None = None,
        durable: bool | None = None,
        ui_visibility: ToolUIVisibility | None = None,
        defer_loading: bool = False,
        include_return_schema: bool | None = None,
    ) -> Any:
        """Decorator to register a function tool (taking [`RunContext`][pydantic_ai.tools.RunContext]) on this capability.

        Mirrors [`Agent.tool`][pydantic_ai.agent.Agent.tool]: the tool is added to this capability's
        function toolset and registered with the agent whenever the capability is active.
        """
        decorator = self._function_toolset.tool(
            name=name,
            description=description,
            retries=retries,
            prepare=prepare,
            args_validator=args_validator,
            docstring_format=docstring_format,
            require_parameter_descriptions=require_parameter_descriptions,
            schema_generator=schema_generator,
            strict=strict,
            sequential=sequential,
            requires_approval=requires_approval,
            metadata=metadata,
            tool_kind=_tool_kind_id(tool_kind),
            annotations=annotations,
            timeout=timeout,
            durable=durable,
            ui_visibility=ui_visibility,
            defer_loading=defer_loading,
            include_return_schema=include_return_schema,
        )
        return decorator if func is None else decorator(func)

    @overload
    def instructions(
        self, func: Callable[[RunContext[AgentDepsT]], str | None], /
    ) -> Callable[[RunContext[AgentDepsT]], str | None]: ...

    @overload
    def instructions(
        self, func: Callable[[RunContext[AgentDepsT]], Awaitable[str | None]], /
    ) -> Callable[[RunContext[AgentDepsT]], Awaitable[str | None]]: ...

    @overload
    def instructions(self, func: Callable[[], str | None], /) -> Callable[[], str | None]: ...

    @overload
    def instructions(self, func: Callable[[], Awaitable[str | None]], /) -> Callable[[], Awaitable[str | None]]: ...

    @overload
    def instructions(
        self, func: Callable[[RunContext[AgentDepsT]], str | InstructionPart | None], /
    ) -> Callable[[RunContext[AgentDepsT]], str | InstructionPart | None]: ...

    @overload
    def instructions(
        self, func: Callable[[RunContext[AgentDepsT]], Awaitable[str | InstructionPart | None]], /
    ) -> Callable[[RunContext[AgentDepsT]], Awaitable[str | InstructionPart | None]]: ...

    @overload
    def instructions(
        self, func: Callable[[], str | InstructionPart | None], /
    ) -> Callable[[], str | InstructionPart | None]: ...

    @overload
    def instructions(
        self, func: Callable[[], Awaitable[str | InstructionPart | None]], /
    ) -> Callable[[], Awaitable[str | InstructionPart | None]]: ...

    @overload
    def instructions(
        self, /, *, name: str | None = None, on_change: InstructionChangePolicy = 'rewrite'
    ) -> Callable[[InstructionFunc[AgentDepsT]], InstructionFunc[AgentDepsT]]: ...

    def instructions(
        self,
        func: InstructionFunc[AgentDepsT] | None = None,
        /,
        *,
        name: str | None = None,
        on_change: InstructionChangePolicy = 'rewrite',
    ) -> Callable[[InstructionFunc[AgentDepsT]], InstructionFunc[AgentDepsT]] | InstructionFunc[AgentDepsT]:
        """Decorator to register an instructions function on this capability.

        Mirrors `Agent.instructions`: the function may take
        [`RunContext`][pydantic_ai.tools.RunContext] (or no arguments), may be sync or async, and is
        appended to any instructions provided via the `instructions=` field.

        Example:
        ```python
        from pydantic_ai import RunContext
        from pydantic_ai.capabilities import Capability

        cap = Capability[str](instructions='base instructions')

        @cap.instructions
        async def dynamic(ctx: RunContext[str]) -> str:
            return f'extra: {ctx.deps}'
        ```

        Args:
            func: The instructions function to register.
            name: An optional name for the instruction part this function produces, keyed as
                `'capability:<capability id>:<name>'` on
                [`InstructionPart.id`][pydantic_ai.messages.InstructionPart.id] so an application can
                address this part specifically, where the capability's own key addresses everything it
                contributes. Requires the capability to have an
                [`id`][pydantic_ai.capabilities.AbstractCapability.id] — without one there is no source
                key to qualify the name against, so the part stays unaddressable. See
                [instruction parts](../agent.md#instruction-parts).
            on_change: Whether to rewrite the instruction prefix (the default) or append full
                replacements when this block changes. Appending requires an addressable instruction
                identity; otherwise it warns and rewrites. The function still runs on every request.
                Use `'append'` for instructions that change mid-conversation, to keep the cached
                prefix; see [appending instruction changes](../agent.md#appending-instruction-changes).
                Build the text only from state you control; see [keep untrusted text out of instructions](../agent.md#untrusted-instruction-text).
        """
        if name is not None:
            validate_instruction_name(name)

        def decorator(
            func_: InstructionFunc[AgentDepsT],
        ) -> InstructionFunc[AgentDepsT]:
            source = CapabilityInstructionSource(self.id) if self.id is not None else None
            self._instructions.append(
                SourcedInstruction(
                    func_,
                    name=name,
                    id=InstructionId(source, name=name) if source is not None else None,
                    source=source,
                    dynamic=True,
                    on_change=on_change,
                )
            )
            return func_

        return decorator if func is None else decorator(func)

    def state(
        self,
        *,
        authority: Authority,
        key: str | None = None,
        description: str | None = None,
        render: Callable[[Any], StructuredContent] | None = None,
        on_change: Literal['append', 'rewrite'] = 'append',
        placement: PendingMessagePlacement = 'before_prompt',
    ) -> StateDecorator[AgentDepsT]:
        """Decorator to register a function that generates the current value of a piece of state the model sees.

        Mirrors [`Agent.state`][pydantic_ai.agent.Agent.state]: the state is generated from the run context when each
        model request is made, such as by looking something up, reading a cache or reading `deps`, and isn't where this
        capability keeps its own run state, which is never sent to the model. A value your code reads at run time rather
        than writes itself belongs in state, not in instructions, even when it doesn't change. The function may take
        [`RunContext`][pydantic_ai.tools.RunContext] (or no arguments) and may be sync or async, and the key defaults to
        its name. The state is stated as this capability's, at no more than its
        [`authority`][pydantic_ai.capabilities.AbstractCapability.authority], once it's loaded if it
        [defers loading][pydantic_ai.capabilities.AbstractCapability.defer_loading]. Under
        [durable execution](../durable_execution/overview.md) the function runs in workflow code, and again on every
        replay, so it must be deterministic: read values from the run's `deps`, or fetch them through a
        [durable operation][pydantic_ai.capabilities.durable_operation], and don't read a clock, use randomness or do
        I/O directly.

        Example:
        ```python
        from pydantic_ai import RunContext
        from pydantic_ai.capabilities import Capability

        cap = Capability[dict[str, int]](id='cart')

        @cap.state(authority='user')
        def cart(ctx: RunContext[dict[str, int]]) -> dict[str, int]:
            return ctx.deps
        ```

        Args:
            authority: The [authority][pydantic_ai.messages.Authority] the state is stated with: `'user'` for
                anything the user wrote or controls, `'none'` for what a server or tool reported, `'operator'` only for
                state your own code decides. Required: who the state comes from is the one thing the framework can't
                tell.
            key: The key the state is stated under, shown to the model. Defaults to the function's name.
            description: What the value is, such as `'The items in the user's cart.'`, which the model is told in
                the application's voice with each full value. Stored as the statement's
                [`description`][pydantic_ai.messages.StatePart.description], not in the value; a `StatePart` the
                function returns keeps a description of its own.
            render: How to render the value as text, in place of compact JSON: a function from the value to a
                [`StructuredContent`][pydantic_ai.messages.StructuredContent]. A change to a value rendered this way is
                sent as a unified diff of its text rather than as a JSON Patch.
            on_change: How the history keeps a changed value: see
                [`StatePart.on_change`][pydantic_ai.messages.StatePart.on_change].
            placement: Where in its request a statement is recorded: right before the user's prompt by default, or
                after it. See [`StatePart.placement`][pydantic_ai.messages.StatePart.placement].

        Raises:
            UserError: If the key isn't a valid [`StatePart.key`][pydantic_ai.messages.StatePart.key], or a state
                function for the same key is already registered on this capability.
        """

        def decorator(func: StateFuncT) -> StateFuncT:
            add_state_function(
                self._state,
                func,
                key=key,
                authority=authority,
                description=description,
                render=render,
                on_change=on_change,
                placement=placement,
            )
            return func

        return decorator

    def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any] | None | Awaitable[Mapping[str, Any] | None]:
        """The state the functions registered with [`state`][pydantic_ai.capabilities.Capability.state] generate, by key.

        Each function is called with `ctx`, and its value rendered with its `render=`. A function that returns `None`
        maps its key to `None`, which withdraws it. A subclass or a wrapper that overrides `get_state()` can call this
        to state these keys with its own. It's an awaitable of that mapping when any of the functions is async.
        """
        return merged_state([partial(function.get_state, ctx) for function in self._state.values()])

    async def _collect_state(self, ctx: RunContext[AgentDepsT]) -> list[_StateSource[AgentDepsT]]:
        if not self._states_now(ctx):
            return []
        if type(self).get_state is not Capability.get_state:
            # A subclass that overrides `get_state` decides what this capability says, as a wrapper's override does.
            state = await await_maybe(self.get_state(_state_context(ctx, self)))
            return [_StateSource(self, state or {}, self._state_authority)]
        # Stated as this capability's, so the history names it as their producer, at no more than its authority.
        attributed = _state_context(ctx, self)
        sources: list[_StateSource[AgentDepsT]] = []
        for state in self._state.values():
            sources.append(
                _StateSource(
                    self,
                    await state._resolve(attributed) or {},  # pyright: ignore[reportPrivateUsage]
                    _lower_authority(state.authority, self._effective_authority),
                    on_change=state.on_change,
                )
            )
        return sources

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        # The inherited `get_state` only relays the `@capability.state` functions, so it's a hook only when there are
        # some; a subclass's own `get_state` always is.
        hooks = super()._realtime_uncalled_hooks()
        if self._state or type(self).get_state is not Capability.get_state:
            return hooks
        return tuple(hook for hook in hooks if hook != 'get_state')

    @property
    def _state_authority(self) -> Authority:
        authority = self._effective_authority
        for state in self._state.values():
            authority = _lower_authority(authority, state.authority)
        return authority

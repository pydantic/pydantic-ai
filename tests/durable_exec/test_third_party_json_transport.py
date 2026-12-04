"""A third-party engine whose function tool arguments cross its boundary as JSON, built on the public surface alone.

Its `ParameterTransports` overrides `prepare_function_call` to return `revalidate_function_call`'s result, as the
backend guide says, and its function call transport dumps the arguments with `pydantic_core.to_json`. The shared
dispatch dumps a function tool's `Json` and secret arguments for it first, so they reach its transport as values
its revalidation accepts. Not VCR tests: no provider request is involved.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, Json, Secret, SecretBytes, SecretStr
from pydantic_core import to_json

from pydantic_ai import Agent, ModelMessage, ModelResponse, RunContext, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    BoundDurableOperation,
    DurabilityEngineSpec,
    DurableOperation,
    JournalOperationNamer,
    ParameterTransport,
    ParameterTransports,
    RegisteredOperationBackend,
    RoleBasedOperationConfig,
    ToolsetCallToolParams,
    durable_unit_scope,
    revalidate_function_call,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

SPEC = DurabilityEngineSpec(
    engine_name='Third-party JSON engine',
    durable_unit_noun='unit',
    durable_container_noun='journal',
    codec=JSON_CODEC,
)


class _JsonFunctionCallTransport(ParameterTransport[ToolsetCallToolParams, tuple[bytes, ToolsetCallToolParams]]):
    """Dumps the arguments to JSON as the engine's wire, and records each wire it sends.

    The run context and tool ride along by reference: the claim is only about the arguments.
    """

    def __init__(self, wires: list[dict[str, Any]]) -> None:
        self._wires = wires

    def dump(self, params: ToolsetCallToolParams) -> tuple[bytes, ToolsetCallToolParams]:
        wire = to_json(params.tool_args)
        self._wires.append(json.loads(wire))
        return wire, params

    def load(self, payload: tuple[bytes, ToolsetCallToolParams], *, runtime: object) -> ToolsetCallToolParams:
        wire, params = payload
        return ToolsetCallToolParams(params.name, tool_args=json.loads(wire), ctx=params.ctx, tool=params.tool)


class _JsonParameterTransports(ParameterTransports):
    def __init__(self) -> None:
        self.wires: list[dict[str, Any]] = []

    def function_call(self, toolset: FunctionToolset[Any]) -> _JsonFunctionCallTransport:
        return _JsonFunctionCallTransport(self.wires)

    async def prepare_function_call(
        self, toolset: FunctionToolset[Any], params: ToolsetCallToolParams
    ) -> ToolsetCallToolParams:
        return await revalidate_function_call(toolset, params, engine_spec=SPEC)


class _Bound:
    def __init__(self, operation: DurableOperation[Any, Any, Any]) -> None:
        self.operation = operation

    async def __call__(self, params: Any, *, config: object | None = None) -> Any:
        transport = self.operation.parameter_transport
        loaded = transport.load(transport.dump(params), runtime=None)
        with durable_unit_scope():
            return await self.operation.handler(loaded)


class _JsonBackend(RegisteredOperationBackend[None]):
    def __init__(self) -> None:
        super().__init__(
            namer=JournalOperationNamer('third-party'),
            config=RoleBasedOperationConfig(model=None, event=None, capability=None, tool=None),
            parameter_transports=_JsonParameterTransports(),
        )

    def register(
        self, operation: DurableOperation[Any, Any, Any], *, name: str, config: None
    ) -> tuple[BoundDurableOperation[Any, Any, Any], Sequence[Callable[..., object]]]:
        return _Bound(operation), ()


class ThirdPartyJsonDurability(BaseDurabilityCapability[Any]):
    engine_spec = SPEC

    def __init__(self) -> None:
        super().__init__()
        self.backend = _JsonBackend()

    @property
    def in_durable_context(self) -> bool:
        return True

    def get_durable_operation_backend(self) -> _JsonBackend:
        return self.backend


def _wires(durability: ThirdPartyJsonDurability) -> list[dict[str, Any]]:
    transports = durability.backend.parameter_transports
    assert isinstance(transports, _JsonParameterTransports)
    return transports.wires


def _call_once(name: str, args: dict[str, Any]) -> FunctionModel:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            return ModelResponse(parts=[TextPart(f'{returns[0].outcome}: {returns[0].content}')])
        return ModelResponse(parts=[ToolCallPart(name, args)])

    return FunctionModel(model)


async def test_json_arguments_reach_a_third_party_transport_as_json_strings() -> None:
    """A validated `Json` value is the parsed list, which `revalidate_function_call` rejects with `json_type`.

    So the dispatch hands the engine's transport the JSON string again, and the tool gets the parsed list.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(_call_once('sum_nums', {'nums': '[1, 2]'}), name='third-party-json', capabilities=[durability])
    seen: list[list[int]] = []

    @agent.tool_plain
    def sum_nums(nums: Json[list[int]]) -> int:
        seen.append(nums)
        return sum(nums)

    result = await agent.run('sum')

    assert result.output == 'success: 3'
    assert seen == [[1, 2]]
    assert _wires(durability) == [{'nums': '[1,2]'}]


@dataclass
class _AddSession(AbstractCapability[Any]):
    """Adds a secret argument the model's response doesn't hold."""

    session: SecretStr = field(default_factory=lambda: SecretStr('s3ss10n'))

    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        return {**args, 'session': self.session}


def _from_vault(ref: str) -> str:
    # Revalidation in the unit runs the validator again, on the value it built.
    return ref if ref.startswith('vault:') else f'vault:{ref}'


async def test_secret_arguments_reach_a_third_party_transport_as_their_values() -> None:
    """`SecretStr`, `SecretBytes` and `Secret[T]` dump as `'**********'` in JSON mode, which the tool would get.

    So the dispatch hands the engine's transport their values: those the model sent, one a validator built and one
    a hook added, neither of which the model's response holds. The decision on #13942 sends secret tool arguments to
    a JSON engine's worker with their values, only for tools whose schema declares them.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(
        _call_once('login', {'token': 'hunter2', 'key': 'k3y', 'pin': 1234, 'derived': 'ref'}),
        name='third-party-secrets',
        capabilities=[durability, _AddSession()],
    )
    seen: list[tuple[str, bytes, int, str, str | None]] = []

    @agent.tool_plain
    def login(
        token: SecretStr,
        key: SecretBytes,
        pin: Secret[int],
        derived: Annotated[SecretStr, BeforeValidator(_from_vault)],
        session: SecretStr | None = None,
    ) -> str:
        seen.append(
            (
                token.get_secret_value(),
                key.get_secret_value(),
                pin.get_secret_value(),
                derived.get_secret_value(),
                session.get_secret_value() if session is not None else None,
            )
        )
        return 'ok'

    result = await agent.run('log in')

    assert result.output == 'success: ok'
    assert seen == [('hunter2', b'k3y', 1234, 'vault:ref', 's3ss10n')]
    assert _wires(durability) == [
        {'token': 'hunter2', 'key': 'k3y', 'pin': 1234, 'derived': 'vault:ref', 'session': 's3ss10n'}
    ]


async def test_a_tools_validation_unit_gets_json_and_secret_arguments_prepared_too() -> None:
    """A tool with an `args_validator` runs it in its own durable unit, which revalidates the arguments as well.

    So the dispatch prepares the arguments for that unit's transport too: both wires carry the JSON string and the
    secret's value, and the validator and the tool both get the parsed list and the secret.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(
        _call_once('pay', {'amounts': '[1, 2]', 'token': 'hunter2'}),
        name='third-party-validate',
        capabilities=[durability],
    )
    validated: list[tuple[list[int], str]] = []
    seen: list[tuple[list[int], str]] = []

    def check(ctx: RunContext[None], amounts: Json[list[int]], token: SecretStr) -> None:
        validated.append((amounts, token.get_secret_value()))

    @agent.tool_plain(args_validator=check)
    def pay(amounts: Json[list[int]], token: SecretStr) -> str:
        seen.append((amounts, token.get_secret_value()))
        return 'paid'

    result = await agent.run('pay')

    assert result.output == 'success: paid'
    assert validated == [([1, 2], 'hunter2')]
    assert seen == [([1, 2], 'hunter2')]
    assert _wires(durability) == [
        {'amounts': '[1,2]', 'token': 'hunter2'},
        {'amounts': '[1,2]', 'token': 'hunter2'},
    ]


class Login(BaseModel):
    model_config = ConfigDict(validate_by_name=True)

    token: SecretStr = Field(alias='apiToken')


async def test_a_third_party_transport_gets_a_nested_model_by_field_name() -> None:
    """A third-party engine gets Pydantic's default `by_alias`, so a model nested in a secret argument dumps by name.

    The tool's schema reads it back here because the model also validates by name.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(
        _call_once('sign_in', {'login': {'apiToken': 'hunter2'}}), name='third-party-alias', capabilities=[durability]
    )
    seen: list[str] = []

    @agent.tool_plain
    def sign_in(login: Login) -> str:
        seen.append(login.token.get_secret_value())
        return 'ok'

    result = await agent.run('sign in')

    assert result.output == 'success: ok'
    assert seen == ['hunter2']
    assert _wires(durability) == [{'login': {'token': 'hunter2'}}]


async def test_arguments_without_json_or_secrets_reach_a_third_party_transport_as_they_are() -> None:
    """A tool whose schema declares no `Json` value or secret gets its arguments to the transport unchanged."""
    durability = ThirdPartyJsonDurability()
    agent = Agent(_call_once('greet', {'name': 'Ada'}), name='third-party-plain', capabilities=[durability])

    @agent.tool_plain
    def greet(name: str) -> str:
        return f'hi {name}'

    result = await agent.run('greet')

    assert result.output == 'success: hi Ada'
    assert _wires(durability) == [{'name': 'Ada'}]

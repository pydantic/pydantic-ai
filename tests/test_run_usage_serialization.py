import pytest
from pydantic import TypeAdapter

from pydantic_ai import UsageLimitExceeded
from pydantic_ai.usage import RunUsage, UsageLimits


def test_legacy_run_usage_counts_towards_token_limit() -> None:
    adapter = TypeAdapter(RunUsage)
    usage = adapter.validate_json(b'{"requests":1,"request_tokens":15,"response_tokens":6}')
    assert usage == RunUsage(requests=1, input_tokens=15, output_tokens=6)
    with pytest.raises(UsageLimitExceeded, match='total_tokens_limit'):
        UsageLimits(total_tokens_limit=20).check_before_request(usage)


def test_run_usage_prefers_current_token_names_and_defaults_legacy_nulls() -> None:
    usage = TypeAdapter(RunUsage).validate_json(b'{"input_tokens":3,"request_tokens":15,"response_tokens":null}')
    assert usage == RunUsage(input_tokens=3, output_tokens=0)

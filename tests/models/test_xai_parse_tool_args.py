from pydantic_ai.models.xai import _parse_tool_args


def test_parse_tool_args_returns_empty_dict_for_non_dict_json():
    assert _parse_tool_args('{"a": 1}') == {"a": 1}
    assert _parse_tool_args("[]") == {}
    assert _parse_tool_args("123") == {}
    assert _parse_tool_args("null") == {}
    assert _parse_tool_args("not-json") == {}

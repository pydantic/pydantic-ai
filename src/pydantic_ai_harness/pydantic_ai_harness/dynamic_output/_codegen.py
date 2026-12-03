"""Compile a JSON Schema into a deterministic Pydantic v2 Python module."""

from __future__ import annotations

import json
import keyword
import re
from collections.abc import Mapping

_NAME_RE = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}')
_CAMEL_BOUNDARY_1 = re.compile(r'([A-Z]+)([A-Z][a-z])')
_CAMEL_BOUNDARY_2 = re.compile(r'([a-z0-9])([A-Z])')
_MULTI_UNDERSCORE = re.compile(r'_+')

_INSTALL_HINT = (
    '`datamodel-code-generator` is required for `DynamicOutput`. Install `pydantic-ai-harness[dynamic-output]`.'
)


class OutputModelError(Exception):
    """Raised when an authored output schema fails linting, code generation, or loading."""


def normalize_schema_name(name: str) -> tuple[str, str]:
    """Validate `name` and return `(slug, class_name)`.

    `slug` is a lowercase `snake_case` identifier used for versioned filenames (`<slug>.v<version>.py`)
    and manifest keys so PascalCase and snake_case spellings refer to the same schema across filesystems.
    `class_name` is the PascalCase Python class name passed to code generation.
    """
    if not _NAME_RE.fullmatch(name):
        raise ValueError(
            f'Invalid output schema name {name!r}: use at most 64 ASCII letters, digits, and underscores, '
            'starting with a letter.'
        )
    step1 = _CAMEL_BOUNDARY_1.sub(r'\1_\2', name)
    step2 = _CAMEL_BOUNDARY_2.sub(r'\1_\2', step1)
    slug = _MULTI_UNDERSCORE.sub('_', step2).strip('_').lower()
    class_name = ''.join(part.capitalize() for part in slug.split('_') if part)
    if keyword.iskeyword(class_name) or not class_name.isidentifier():
        raise ValueError(f'Invalid output schema name {name!r}: {class_name!r} is not a valid class name.')
    return slug, class_name


def generate_pydantic_model(schema: Mapping[str, object], *, class_name: str) -> str:
    """Compile `schema` into a Pydantic v2 Python module defining `class_name`.

    Uses a deterministic `datamodel-code-generator` preset: Pydantic v2 `BaseModel`,
    Python 3.11+ typing syntax, `snake_case` field names with `populate_by_name=True`,
    strict local `$ref` resolution with remote references disabled, no timestamp header,
    and built-in formatting.
    """
    try:
        from datamodel_code_generator import (
            DataModelType,
            Formatter,
            InputFileType,
            PythonVersion,
            generate,
        )
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    try:
        schema_json = json.dumps(dict(schema), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise OutputModelError(f'Schema is not valid JSON: {exc}') from exc

    try:
        generated = generate(
            schema_json,
            input_file_type=InputFileType.JsonSchema,
            output_model_type=DataModelType.PydanticV2BaseModel,
            target_python_version=PythonVersion.PY_311,
            class_name=class_name,
            disable_timestamp=True,
            snake_case_field=True,
            allow_population_by_field_name=True,
            field_constraints=True,
            use_annotated=True,
            use_schema_description=True,
            use_field_description=False,
            use_standard_collections=True,
            use_union_operator=True,
            strict_refs=True,
            allow_remote_refs=False,
            formatters=[Formatter.BUILTIN],
        )
    except Exception as exc:
        raise OutputModelError(f'Code generation failed for {class_name!r}: {exc}') from exc

    if not isinstance(generated, str) or not generated.strip():
        raise OutputModelError(f'Code generation produced no Python source for {class_name!r}.')

    return generated

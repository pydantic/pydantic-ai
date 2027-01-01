from __future__ import annotations as _annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import indent

from pytest_examples import CodeExample, find_examples
from pytest_examples.config import ExamplesConfig as BaseExamplesConfig
from ruff.__main__ import find_ruff_bin


@dataclass
class ExamplesConfig(BaseExamplesConfig):
    known_first_party: list[str] = field(default_factory=list[str])

    def ruff_config(self) -> tuple[str, ...]:
        config = super().ruff_config()
        if self.known_first_party:  # pragma: no branch
            config = (*config, '--config', f'lint.isort.known-first-party = {self.known_first_party}')
        return config


def _find_skill_examples() -> list[CodeExample]:
    # Skill examples are package assets for agents, not executable docs pages.
    # Lint them to catch stale Python snippets without running model/file-system examples.
    root_dir = Path(__file__).parent.parent
    os.chdir(root_dir)
    return list(find_examples('pydantic_ai_slim/pydantic_ai/.agents'))


def test_skill_examples_lint(tmp_path: Path) -> None:
    examples = _find_skill_examples()
    assert examples, 'no skill examples discovered'
    config = ExamplesConfig(
        ruff_ignore=['D', 'Q001'],
        target_version='py311',
        line_length=120,
        isort=True,
        upgrade=True,
        quotes='single',
        known_first_party=['pydantic_ai', 'pydantic_evals', 'pydantic_graph'],
    )
    by_name: dict[str, CodeExample] = {}
    files: list[str] = []
    for idx, example in enumerate(examples):
        file_path = tmp_path / f'skill_{idx:04d}.py'
        file_path.write_text(example.source, encoding='utf-8')
        by_name[file_path.name] = example
        files.append(str(file_path))

    result = subprocess.run(
        [find_ruff_bin(), 'check', '--output-format=concise', *config.ruff_config(), *files],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:  # pragma: no cover
        output = re.sub(
            r'^([^:\n]+):(\d+)',
            lambda m: (
                f'{by_name[Path(m.group(1)).name].path}:{int(m.group(2)) + by_name[Path(m.group(1)).name].start_line}'
                if Path(m.group(1)).name in by_name
                else m.group(0)
            ),
            result.stdout or result.stderr,
            flags=re.MULTILINE,
        )
        raise AssertionError(f'ruff failed:\n{indent(output, "  ")}')

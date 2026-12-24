"""`FileSystem` options added for single-writer coding agents: `content_hashes`, `max_read_chars`, batch edits, a root above the working directory, and `max_retries`."""

import os
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.file_system import FILE_SYSTEM_TOOL_NAMES, FileSystem, FileSystemToolset, Replacement

from .._tool_calls import call_tool, call_tools


def toolset(root: Path, **settings: object) -> FileSystemToolset[None]:
    capability = FileSystem[None](root_dir=root, **settings)  # pyright: ignore[reportArgumentType]
    built = capability.get_toolset()
    assert isinstance(built, FileSystemToolset)
    return built


async def call(
    root: Path, name: str, arguments: dict[str, object], *, working_dir: Path | None = None, **settings: object
) -> str:
    """Call a tool of a `FileSystem` bounded by `root`, in a workspace at `working_dir` (by default `root`)."""
    capability = FileSystem[None](root_dir=root, **settings)  # pyright: ignore[reportArgumentType]
    return await call_tool([capability], name, arguments, workspace=LocalWorkspaceBackend(working_dir or root))


class TestContentHashes:
    async def test_schema_omits_expected_hash(self, tmp_path: Path) -> None:
        model = TestModel(call_tools=[])
        await Agent(model, capabilities=[FileSystem(root_dir=tmp_path, content_hashes=False)]).run(
            'Inspect', workspace=LocalWorkspaceBackend(tmp_path)
        )
        assert model.last_model_request_parameters is not None
        schemas = {t.name: t.parameters_json_schema for t in model.last_model_request_parameters.function_tools}
        assert 'expected_hash' not in schemas['write_file']['properties']
        assert 'expected_hash' not in schemas['edit_file']['properties']
        assert 'replacements' in schemas['edit_file']['properties']

        model = TestModel(call_tools=[])
        await Agent(model, capabilities=[FileSystem(root_dir=tmp_path)]).run(
            'Inspect', workspace=LocalWorkspaceBackend(tmp_path)
        )
        assert model.last_model_request_parameters is not None
        schemas = {t.name: t.parameters_json_schema for t in model.last_model_request_parameters.function_tools}
        assert 'expected_hash' in schemas['write_file']['properties']
        assert 'expected_hash' in schemas['edit_file']['properties']

    async def test_results_omit_hashes(self, tmp_path: Path) -> None:
        written = await call(tmp_path, 'write_file', {'path': 'f.txt', 'content': 'one\ntwo\n'}, content_hashes=False)
        assert written == 'Wrote 8 chars (2 lines) to f.txt.'
        edited = await call(
            tmp_path, 'edit_file', {'path': 'f.txt', 'old_text': 'one', 'new_text': 'uno'}, content_hashes=False
        )
        assert edited == 'Edited f.txt.'
        read = await call(tmp_path, 'read_file', {'path': 'f.txt'}, content_hashes=False)
        assert read.startswith('[f.txt | 2 lines]\n')
        assert 'hash' not in read
        assert (tmp_path / 'f.txt').read_text() == 'uno\ntwo\n'


class TestReplacements:
    async def test_batch_is_sequential(self, tmp_path: Path) -> None:
        path = tmp_path / 'f.txt'
        path.write_bytes(b'one\r\ntwo\r\n')
        result = await call(
            tmp_path,
            'edit_file',
            {
                'path': 'f.txt',
                'replacements': [
                    {'old_text': 'one', 'new_text': 'three'},
                    {'old_text': 'three', 'new_text': 'four'},
                ],
            },
        )
        assert result.startswith('Edited f.txt. [hash:')
        assert path.read_bytes() == b'four\r\ntwo\r\n'

    async def test_not_found_points_at_the_closest_lines(self, tmp_path: Path) -> None:
        """A failed match echoes the closest file lines, numbered, so correcting it needs no re-read."""
        path = tmp_path / 'f.txt'
        path.write_bytes(b'def greet(name):\r\n    return f"hello {name}"\r\n')
        result = await call(
            tmp_path,
            'edit_file',
            {'old_text': 'def greet(name):\n    return f"hello {names}"\n', 'new_text': 'x'},
        )
        assert 'old_text not found in f.txt. No changes were written.' in result
        assert 'The closest lines in the file are 1-2:' in result
        assert '     1\tdef greet(name):' in result
        assert '     2\t    return f"hello {name}"' in result

    async def test_not_found_without_a_close_match_has_no_hint(self, tmp_path: Path) -> None:
        """Unrelated `old_text` gets the plain message; a hint needs a shared stretch worth pointing at."""
        (tmp_path / 'f.txt').write_bytes(b'one x x')
        result = await call(tmp_path, 'edit_file', {'old_text': 'missing', 'new_text': '3'})
        assert 'old_text not found in f.txt. No changes were written.' in result
        assert 'closest' not in result

    async def test_not_found_hint_skipped_for_huge_files(self, tmp_path: Path) -> None:
        """Above the probe's size cap the plain message stands; the hint is best-effort, the edit is not."""
        (tmp_path / 'f.txt').write_bytes(b'x' * 2_000_001 + b'\nsecond line\n')
        result = await call(tmp_path, 'edit_file', {'old_text': 'second line hero', 'new_text': 'second line'})
        assert 'old_text not found in f.txt. No changes were written.' in result
        assert 'closest' not in result

    @pytest.mark.parametrize(
        'arguments,message',
        [
            ({'replacements': []}, 'non-empty replacements list'),
            ({}, 'Provide old_text and new_text'),
            ({'old_text': 'one'}, 'Provide old_text and new_text'),
            (
                {'old_text': 'one', 'new_text': 'two', 'replacements': [{'old_text': 'one', 'new_text': 'two'}]},
                'not both',
            ),
            (
                {'replacements': [{'old_text': 'one', 'new_text': 'two'}, {'old_text': 'missing', 'new_text': '3'}]},
                'replacement 2 not found in f.txt. No changes were written.',
            ),
            ({'replacements': [{'old_text': 'x', 'new_text': 'y'}]}, 'old_text found 2 times'),
            ({'old_text': '', 'new_text': 'two'}, 'old_text is empty'),
            ({'old_text': 'x', 'new_text': 'two'}, 'old_text found 2 times'),
        ],
    )
    async def test_invalid_batch_leaves_file_unchanged(
        self, tmp_path: Path, arguments: dict[str, object], message: str
    ) -> None:
        path = tmp_path / 'f.txt'
        path.write_text('one x x')
        assert message in await call(tmp_path, 'edit_file', {'path': 'f.txt', **arguments})
        assert path.read_text() == 'one x x'

    async def test_binary_files_are_not_edited(self, tmp_path: Path) -> None:
        path = tmp_path / 'blob.bin'
        path.write_bytes(b'a\0b')
        assert 'binary file' in await call(
            tmp_path, 'edit_file', {'path': 'blob.bin', 'old_text': 'a', 'new_text': 'c'}
        )
        assert path.read_bytes() == b'a\0b'

    async def test_direct_method_keeps_single_pair(self, tmp_path: Path) -> None:
        (tmp_path / 'f.txt').write_text('one')
        assert (
            await toolset(tmp_path).edit_file('f.txt', 'one', 'two', workspace=LocalWorkspaceBackend(tmp_path))
        ).startswith('Edited f.txt.')
        assert (tmp_path / 'f.txt').read_text() == 'two'
        assert Replacement(old_text='a', new_text='b').new_text == 'b'


class TestMaxReadChars:
    async def test_window_ends_on_a_complete_line(self, tmp_path: Path) -> None:
        (tmp_path / 'wide.txt').write_text(''.join(f'line {i} ' + 'x' * 40 + '\n' for i in range(10)))
        output = await call(tmp_path, 'read_file', {'path': 'wide.txt'}, max_read_chars=400)
        body = output.splitlines()[1:]
        assert body[:-1] == [f'{i + 1:>6}\tline {i} ' + 'x' * 40 for i in range(2)]
        assert body[-1] == '... (8 more lines. Use offset=3 to continue reading.)'
        assert '     3\tline 2' in await call(
            tmp_path, 'read_file', {'path': 'wide.txt', 'offset': 3}, max_read_chars=400
        )

    async def test_limit_still_applies_within_the_budget(self, tmp_path: Path) -> None:
        (tmp_path / 'short.txt').write_text('a\nb\nc\n')
        output = await call(tmp_path, 'read_file', {'path': 'short.txt', 'limit': 2}, max_read_chars=400)
        assert output.endswith('... (1 more lines. Use offset=3 to continue reading.)\n')

    async def test_oversized_line_is_named_and_skippable(self, tmp_path: Path) -> None:
        (tmp_path / 'minified.js').write_text('short\n' + 'y' * 500 + '\nafter\n')
        output = await call(tmp_path, 'read_file', {'path': 'minified.js', 'offset': 2}, max_read_chars=400)
        assert output.splitlines()[1:] == [
            '... (Line 2 is 501 characters and does not fit the read window. '
            'Use offset=3 to skip it, or a shell byte range to inspect it.)'
        ]
        skipped = await call(tmp_path, 'read_file', {'path': 'minified.js', 'offset': 3}, max_read_chars=400)
        assert skipped.splitlines()[1:] == ['     3\tafter']

    async def test_oversized_cut_line_is_named_with_its_real_length(self, tmp_path: Path) -> None:
        (tmp_path / 'minified.js').write_text('short\n' + 'y' * 5000 + '\nafter\n')
        output = await call(
            tmp_path, 'read_file', {'path': 'minified.js', 'offset': 2}, max_read_chars=400, max_line_chars=1000
        )
        assert output.splitlines()[1:] == [
            '... (Line 2 is 5,001 characters and does not fit the read window. '
            'Use offset=3 to skip it, or a shell byte range to inspect it.)'
        ]

    async def test_bounds_the_whole_result(self, tmp_path: Path) -> None:
        (tmp_path / 'wide.txt').write_text(''.join(f'line {i} ' + 'x' * 40 + '\n' for i in range(100)))
        for offset in (1, 2, 3, 4):
            output = await call(tmp_path, 'read_file', {'path': 'wide.txt', 'offset': offset}, max_read_chars=400)
            assert len(output) <= 400 and output.endswith('to continue reading.)\n')

    async def test_long_path_label_is_abbreviated(self, tmp_path: Path) -> None:
        (tmp_path / 'wide.txt').write_text('a\nb\n')
        path = './' * 300 + 'wide.txt'
        output = await call(tmp_path, 'read_file', {'path': path}, max_read_chars=400)
        assert len(output) <= 400 and output.startswith('[...') and output.endswith('     2\tb\n')

    def test_must_be_positive(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match='max_read_chars'):
            FileSystem[None](root_dir=tmp_path, max_read_chars=0)


class TestRootAboveTheWorkingDirectory:
    """A `root_dir` above the working directory: relative paths resolve from the working directory."""

    @pytest.mark.parametrize('search_path', ['.', 'src', '../shared'])
    @pytest.mark.parametrize(
        'name,arguments',
        [
            ('list_directory', {}),
            ('find_files', {'pattern': 'AGENTS.md'}),
            ('search_files', {'pattern': 'instructions'}),
            ('list_files', {'glob': 'AGENTS.md'}),
            ('grep', {'pattern': 'instructions'}),
        ],
    )
    async def test_discovery_paths_can_be_reused(
        self, tmp_path: Path, search_path: str, name: str, arguments: dict[str, object]
    ) -> None:
        project = tmp_path / 'project'
        project.mkdir()
        directory = (project / search_path).resolve()
        directory.mkdir(exist_ok=True)
        target = directory / 'AGENTS.md'
        target.write_text('Project instructions')
        capability = FileSystem[None](root_dir=tmp_path, tools=FILE_SYSTEM_TOOL_NAMES)
        workspace = LocalWorkspaceBackend(project)

        discovered = await call_tool([capability], name, {'path': search_path, **arguments}, workspace=workspace)
        path = discovered.removeprefix('[1 matching line in 1 file]\n').partition(':')[0].partition('  (')[0]
        assert path == os.path.relpath(target, project)

        decoy = project / target.relative_to(tmp_path)
        decoy.parent.mkdir(parents=True, exist_ok=True)
        decoy.write_text('Different instructions')
        assert 'Project instructions' in await call_tool([capability], 'read_file', {'path': path}, workspace=workspace)
        await call_tool(
            [capability], 'edit_file', {'path': path, 'old_text': 'Project', 'new_text': 'Updated'}, workspace=workspace
        )
        assert target.read_text() == 'Updated instructions'
        await call_tool(
            [capability], 'write_file', {'path': path, 'content': 'Replaced instructions'}, workspace=workspace
        )
        assert target.read_text() == 'Replaced instructions'
        assert decoy.read_text() == 'Different instructions'

    @pytest.mark.parametrize(
        'name,arguments',
        [
            ('list_directory', {}),
            ('find_files', {'pattern': '*.txt'}),
            ('search_files', {'pattern': 'content', 'include_glob': 'project/*.txt'}),
            ('list_files', {'glob': '*.txt'}),
            ('grep', {'pattern': 'content'}),
        ],
    )
    async def test_discovery_preserves_root_relative_access_patterns(
        self, tmp_path: Path, name: str, arguments: dict[str, object]
    ) -> None:
        project = tmp_path / 'project'
        project.mkdir()
        for filename in ['allowed.txt', 'denied.txt', 'other.md']:
            (project / filename).write_text('content')
        capability = FileSystem[None](
            root_dir=tmp_path,
            tools=FILE_SYSTEM_TOOL_NAMES,
            allowed_patterns=['project/*.txt'],
            denied_patterns=['project/denied.txt'],
            read_only_patterns=['project/allowed.txt'],
        )
        workspace = LocalWorkspaceBackend(project)

        result = await call_tool([capability], name, arguments, workspace=workspace)
        path = result.removeprefix('[1 matching line in 1 file]\n').partition(':')[0].partition('  (')[0]
        assert path == 'allowed.txt'
        assert 'content' in await call_tool([capability], 'read_file', {'path': path}, workspace=workspace)
        assert 'protected' in await call_tool(
            [capability], 'write_file', {'path': path, 'content': 'changed'}, workspace=workspace
        )
        assert (project / 'allowed.txt').read_text() == 'content'

    @pytest.mark.parametrize('content_hashes', [False, True])
    async def test_tool_schemas_describe_relative_inputs(self, tmp_path: Path, content_hashes: bool) -> None:
        model = TestModel(call_tools=[])
        await Agent(
            model,
            capabilities=[FileSystem(root_dir=tmp_path, tools=FILE_SYSTEM_TOOL_NAMES, content_hashes=content_hashes)],
        ).run('Inspect tools', workspace=LocalWorkspaceBackend(tmp_path))
        assert model.last_model_request_parameters is not None
        for tool in model.last_model_request_parameters.function_tools:
            description = tool.parameters_json_schema['properties']['path']['description']
            assert 'relative to the working directory' in description

    async def test_relative_paths_resolve_from_the_working_directory(self, tmp_path: Path) -> None:
        project = tmp_path / 'project'
        project.mkdir()
        (tmp_path / 'shared.txt').write_text('outside the project')
        built = toolset(tmp_path)
        workspace = LocalWorkspaceBackend(project)
        await built.write_file('local.txt', 'inside', workspace=workspace)
        assert (project / 'local.txt').read_text() == 'inside'
        assert 'outside the project' in await built.read_file('../shared.txt', workspace=workspace)
        assert 'outside the project' in await built.read_file(str(tmp_path / 'shared.txt'), workspace=workspace)
        assert await built.list_directory('.', workspace=workspace) == await built.list_directory(
            '../project', workspace=workspace
        )

    @pytest.mark.skipif(os.name == 'nt', reason='POSIX symlinks')
    async def test_file_info_reports_the_symlink_in_the_working_directory(self, tmp_path: Path) -> None:
        project = tmp_path / 'project'
        project.mkdir()
        (tmp_path / 'target.txt').write_text('shared')
        (project / 'link.txt').symlink_to(tmp_path / 'target.txt')
        (tmp_path / 'link.txt').write_text('a regular file at the root with the same name')
        info = await toolset(tmp_path).file_info('link.txt', workspace=LocalWorkspaceBackend(project))
        assert 'symlink' in info and 'target.txt' in info

    async def test_traversal_is_still_bounded_by_root(self, tmp_path: Path) -> None:
        project = tmp_path / 'root' / 'project'
        project.mkdir(parents=True)
        result = await call(tmp_path / 'root', 'read_file', {'path': '../../outside.txt'}, working_dir=project)
        root = (tmp_path / 'root').resolve()
        assert (
            f'`{root.parent}/outside.txt` is outside root_dir `{root}`; the file tools only work inside it.' in result
        )
        assert f'Create or clone it inside `{root}`, or use a shell tool if you have one.' in result


class TestMaxRetries:
    """Each denied write asks the model to retry, and the budget bounds how many in a row the run survives."""

    DENIED_WRITE: tuple[str, dict[str, object]] = ('write_file', {'path': '../outside.txt', 'content': 'x'})

    async def test_default_is_the_agent_budget(self, tmp_path: Path) -> None:
        with pytest.raises(UnexpectedModelBehavior, match="Tool 'write_file' exceeded max retries count of 1"):
            await call_tools([FileSystem[None]()], [self.DENIED_WRITE] * 2, workspace=LocalWorkspaceBackend(tmp_path))

    async def test_budget_bounds_consecutive_failures(self, tmp_path: Path) -> None:
        capabilities = [FileSystem[None](max_retries=3)]
        results = await call_tools(capabilities, [self.DENIED_WRITE] * 3, workspace=LocalWorkspaceBackend(tmp_path))
        assert len(results) == 3
        assert all('outside the project root' in result for result in results)
        with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries count of 3'):
            await call_tools(capabilities, [self.DENIED_WRITE] * 4, workspace=LocalWorkspaceBackend(tmp_path))

    def test_must_not_be_negative(self) -> None:
        with pytest.raises(ValueError, match='max_retries must be a non-negative integer, got -1'):
            FileSystem(max_retries=-1)

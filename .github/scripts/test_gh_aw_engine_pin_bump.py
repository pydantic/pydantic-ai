from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter
from typing_extensions import TypedDict

WORKFLOW = Path(__file__).parents[1] / 'workflows' / 'ci.yml'
DEFINITION = 'src/pydantic_ai_harness/gh-aw/pydantic.md'


class Workflow(TypedDict):
    jobs: dict[str, object]


class PinBumpStep(TypedDict, total=False):
    name: str
    run: str


class PinBumpJob(TypedDict):
    steps: list[PinBumpStep]


WORKFLOW_ADAPTER: TypeAdapter[Workflow] = TypeAdapter(Workflow)
PIN_BUMP_JOB_ADAPTER: TypeAdapter[PinBumpJob] = TypeAdapter(PinBumpJob)
OLD_BLOB = '0' * 40
OLD_SHA256 = '1' * 64
LOCK_BLOB = 'b' * 40
LOCK_SHA256 = 'c' * 64


def _definition(version_literal: str, lock_version: str, blob: str = OLD_BLOB, digest: str = OLD_SHA256) -> str:
    return f"""---
name: Pydantic
engine:
  id: pydantic-ai
  version: {version_literal}
runtimes:
  python:
    version: "3.13"
pre-agent-steps:
  - run: |
      lock_version={lock_version}
      lock_blob={blob}
      lock_sha256={digest}
---
engine:
  version: "9.9.9"
"""


def _run_bump(
    tmp_path: Path,
    pinned: str,
    released: str,
    *,
    tag: str = 'v0.55.0',
    stale_pinned: str = '0.55.0',
    snapshot_version: str | None = None,
    existing_title: str = '',
    branch_exists: bool = False,
    branch_content: str | None = None,
    branch_lock_current: bool = False,
    lock_blob: str = LOCK_BLOB,
    pin_prs: str | None = None,
    current_pr: str = '',
) -> tuple[subprocess.CompletedProcess[str], list[str], str, str, str]:
    workflow: object = yaml.safe_load(WORKFLOW.read_text(encoding='utf-8'))
    jobs = WORKFLOW_ADAPTER.validate_python(workflow)['jobs']
    job = PIN_BUMP_JOB_ADAPTER.validate_python(jobs['gh-aw-engine-pin-bump'])
    guard_run = next(
        step['run']
        for step in job['steps']
        if step.get('name') == 'Check whether the release moved past the definition' and 'run' in step
    )
    bump_run = next(
        step['run'] for step in job['steps'] if step.get('name') == 'Open the pin bump pull request' and 'run' in step
    )
    close_run = next(
        step['run']
        for step in job['steps']
        if step.get('name') == 'Close the superseded pin bump pull requests' and 'run' in step
    )
    snapshot = snapshot_version or pinned
    definition = tmp_path / DEFINITION.rsplit('/', maxsplit=1)[-1]
    definition.write_text(_definition(snapshot_version or f'"{snapshot}"', snapshot), encoding='utf-8')
    branch_definition = tmp_path / 'pydantic.branch.md'
    branch_definition.write_text(branch_content or definition.read_text(encoding='utf-8'), encoding='utf-8')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for name in ('grep', 'awk', 'cmp', 'cat', 'cp', 'tee', 'tr'):
        source = shutil.which(name)
        assert source is not None
        (bin_dir / name).symlink_to(source)
    base64 = shutil.which('base64')
    assert base64 is not None
    (bin_dir / 'base64').write_text(
        """#!/bin/bash
if [[ "${1:-}" == -w0 ]]; then
  shift
  if [[ $# -gt 0 ]]; then
    "$BASE64_REAL" -i "$1" | tr -d '\\n'
  else
    "$BASE64_REAL" | tr -d '\\n'
  fi
elif [[ "${1:-}" == -d ]]; then
  shift
  "$BASE64_REAL" -d "$@"
else
  "$BASE64_REAL" "$@"
fi
""",
        encoding='utf-8',
    )
    (bin_dir / 'base64').chmod(0o755)
    ledger = tmp_path / 'gh-calls'
    gh = bin_dir / 'gh'
    gh.write_text(
        """#!/bin/bash
set -e
printf '%s\\n' "$*" >> "$GH_CALLS"
case "$*" in
  "pr list --state open --head gh-aw-engine-pin-"*) printf '%s' "$GH_CURRENT_PR" ;;
  "pr list --state open --app pydantic-docs "*) printf '%s' "$GH_PIN_PRS" ;;
  "pr close "*) ;;
  "pr list "*) if [[ -n "$GH_EXISTING_TITLE" ]]; then printf '%s\\n' "$GH_EXISTING_TITLE"; fi ;;
  "api repos/fixture/repository/git/ref/heads/main --jq .object.sha") printf 'base-sha\\n' ;;
  *"/contents/src/pydantic_ai_harness/gh-aw/pydantic.md?ref=base-sha"*) cat "$GH_SNAPSHOT" ;;
  "api repos/fixture/repository/git/ref/heads/gh-aw-engine-pin-"*)
    if [[ "$GH_BRANCH_EXISTS" == true ]]; then printf 'branch-sha\\n'; else exit 1; fi
    ;;
  "api repos/fixture/repository/git/refs "*) ;;
  *"/contents/src/pydantic_ai_harness/gh-aw/requirements."*"--jq .sha"*) printf 'lock-file-sha\\n' ;;
  *"/contents/src/pydantic_ai_harness/gh-aw/requirements."*"?ref=gh-aw-engine-pin-"*)
    path="${2%%\\?*}"
    cat "$GH_BRANCH_LOCKS/${path##*/}"
    ;;
  *"-X PUT repos/fixture/repository/contents/src/pydantic_ai_harness/gh-aw/requirements."*)
    [[ "$5" == --input ]]
    cp "$6" "$GH_LOCK_PUTS/${4##*/}.json"
    ;;
  *"/contents/src/pydantic_ai_harness/gh-aw/pydantic.md"*"--jq .sha"*) printf 'file-sha\\n' ;;
  *"/contents/src/pydantic_ai_harness/gh-aw/pydantic.md?ref=gh-aw-engine-pin-"*)
    cat "$GH_BRANCH_CONTENT" | tee "$GH_BRANCH_READ"
    ;;
  *"-X PUT repos/fixture/repository/contents/src/pydantic_ai_harness/gh-aw/pydantic.md"*)
    has_expected_sha=false
    for argument in "$@"; do
      case "$argument" in
        sha=file-sha) has_expected_sha=true ;;
        content=*) printf '%s' "${argument#content=}" | base64 -d > "$GH_UPDATED_CONTENT" ;;
      esac
    done
    [[ "$has_expected_sha" == true ]]
    ;;
  "pr create "*) cp "$GH_BODY" "$GH_CREATED_BODY" ;;
  *) exit 2 ;;
esac
""",
        encoding='utf-8',
    )
    gh.chmod(0o755)
    assert shutil.which('gh', path=str(bin_dir)) == str(gh)
    runner_temp = tmp_path / 'runner-temp'
    compiled = runner_temp / 'gh-aw-engine-lock'
    compiled.mkdir(parents=True)
    branch_locks = tmp_path / 'branch-locks'
    branch_locks.mkdir()
    for name in ('requirements.in', 'requirements.txt'):
        (compiled / name).write_text(f'compiled {name}\n', encoding='utf-8')
        (branch_locks / name).write_text(f'{"compiled" if branch_lock_current else "old"} {name}\n', encoding='utf-8')
    lock_puts = tmp_path / 'lock-puts'
    lock_puts.mkdir()
    output = tmp_path / 'github-output'
    env = {
        'PATH': str(bin_dir),
        'GITHUB_OUTPUT': str(output),
        'RUNNER_TEMP': str(runner_temp),
        'GITHUB_REF_NAME': tag,
        'GITHUB_REPOSITORY': 'fixture/repository',
        'GITHUB_SERVER_URL': 'https://github.com',
        'GITHUB_RUN_ID': '123',
        'GH_REPO': 'fixture/repository',
        'DEFAULT_BRANCH': 'main',
        'RELEASED': released,
        # Keep the stale job output present so the regression catches the old equality guard.
        'PINNED': stale_pinned,
        'GH_CALLS': str(ledger),
        'GH_SNAPSHOT': str(definition),
        'GH_BODY': str(runner_temp / 'pin-bump.md'),
        'GH_CREATED_BODY': str(tmp_path / 'created-body.md'),
        'GH_UPDATED_CONTENT': str(tmp_path / 'updated-content.md'),
        'BASE64_REAL': base64,
        'GH_EXISTING_TITLE': existing_title,
        'GH_BRANCH_EXISTS': str(branch_exists).lower(),
        'GH_BRANCH_CONTENT': str(branch_definition),
        'GH_BRANCH_READ': str(tmp_path / 'branch-read.md'),
        'GH_PIN_PRS': pin_prs or '',
        'GH_CURRENT_PR': current_pr,
        'GH_BRANCH_LOCKS': str(branch_locks),
        'GH_LOCK_PUTS': str(lock_puts),
        'LOCK_BLOB': lock_blob,
        'LOCK_SHA256': LOCK_SHA256,
    }
    shell = shutil.which('bash')
    assert shell is not None
    guard = subprocess.run([shell, '-e', '-c', guard_run], env=env, text=True, capture_output=True, check=False)
    should_bump = output.exists() and 'bump=true' in output.read_text(encoding='utf-8').splitlines()
    if guard.returncode == 0 and should_bump:
        process = subprocess.run([shell, '-e', '-c', bump_run], env=env, text=True, capture_output=True, check=False)
        if process.returncode == 0 and pin_prs is not None:
            process = subprocess.run(
                [shell, '-e', '-c', close_run], env=env, text=True, capture_output=True, check=False
            )
    else:
        process = guard
    calls = ledger.read_text(encoding='utf-8').splitlines() if ledger.exists() else []
    created_body = (
        (tmp_path / 'created-body.md').read_text(encoding='utf-8') if (tmp_path / 'created-body.md').exists() else ''
    )
    updated_content = (
        (tmp_path / 'updated-content.md').read_text(encoding='utf-8')
        if (tmp_path / 'updated-content.md').exists()
        else ''
    )
    branch_read = (
        (tmp_path / 'branch-read.md').read_text(encoding='utf-8') if (tmp_path / 'branch-read.md').exists() else ''
    )
    return process, calls, created_body, updated_content, branch_read


@pytest.mark.parametrize(('pinned', 'released'), [('0.55.0', '0.54.0'), ('0.55.0', '0.55.0')])
def test_older_or_equal_release_does_not_write_even_when_job_pin_is_stale(tmp_path: Path, pinned: str, released: str):
    process, calls, _, _, _ = _run_bump(tmp_path, pinned, released, stale_pinned='0.53.0')

    assert process.returncode == 0, process.stderr
    assert not any('-X PUT' in call or call.startswith('pr create ') for call in calls)
    assert not any('/git/refs ' in call for call in calls)


def test_exact_open_pull_request_title_stops_after_listing(tmp_path: Path):
    released = '0.55.0'
    title = f'Bump the gh-aw engine pin to `{released}`'

    process, calls, _, updated_content, branch_read = _run_bump(tmp_path, '0.54.0', released, existing_title=title)

    assert process.returncode == 0, process.stderr
    assert len(calls) == 1
    assert calls[0].startswith('pr list ')
    assert updated_content == ''
    assert branch_read == ''


def _bumped(definition: str, pinned: str, released: str) -> str:
    return (
        definition.replace(f'  version: "{pinned}"', f'  version: "{released}"', 1)
        .replace(f'lock_version={pinned}', f'lock_version={released}')
        .replace(OLD_BLOB, LOCK_BLOB)
        .replace(OLD_SHA256, LOCK_SHA256)
    )


def test_existing_release_branch_with_old_file_is_updated_without_ref_creation(tmp_path: Path):
    process, calls, body, updated_content, branch_read = _run_bump(tmp_path, '0.54.0', '0.55.0', branch_exists=True)
    expected_content = _bumped(branch_read, '0.54.0', '0.55.0')
    puts = [call for call in calls if '-X PUT' in call and '/pydantic.md' in call]

    assert process.returncode == 0, process.stderr
    assert branch_read.startswith('---\n') and 'version: "0.54.0"' in branch_read
    assert not any('/git/refs ' in call for call in calls)
    assert len(puts) == 1
    assert 'sha=file-sha' in puts[0]
    assert updated_content == expected_content
    assert sum(call.startswith('pr create ') for call in calls) == 1
    assert 'from `0.54.0` to `0.55.0`' in body


def test_existing_release_branch_with_current_file_skips_put_and_creates_pull_request(tmp_path: Path):
    current_content = _definition('"0.55.0"', '0.55.0', LOCK_BLOB, LOCK_SHA256)
    process, calls, _, updated_content, branch_read = _run_bump(
        tmp_path, '0.54.0', '0.55.0', branch_exists=True, branch_content=current_content, branch_lock_current=True
    )

    assert process.returncode == 0, process.stderr
    assert branch_read == current_content
    assert not any('/git/refs ' in call or '-X PUT' in call for call in calls)
    assert updated_content == ''
    assert sum(call.startswith('pr create ') for call in calls) == 1


@pytest.mark.parametrize(
    ('pinned', 'released'),
    [
        ('0.54.0', '0.54.1'),
        ('0.54.0', '0.55.0'),
        ('0.9.9', '0.10.0'),
        ('0.9.99', '0.10.0'),
        ('1.99.99', '2.0.0'),
    ],
)
def test_newer_release_bumps_from_fetched_snapshot_and_uses_numeric_ordering(
    tmp_path: Path, pinned: str, released: str
):
    if pinned == '0.9.9':
        version_literal = f"'{pinned}'"
    elif pinned == '0.9.99':
        version_literal = pinned
    else:
        version_literal = None
    process, calls, body, updated_content, _ = _run_bump(
        tmp_path, pinned, released, stale_pinned=released, snapshot_version=version_literal
    )

    assert process.returncode == 0, process.stderr
    assert sum('-X PUT' in call and '/pydantic.md' in call for call in calls) == 1
    assert sum(call.startswith('pr create ') for call in calls) == 1
    assert f'from `{pinned}` to `{released}`' in body
    assert updated_content == _bumped(_definition(f'"{pinned}"', pinned), pinned, released)


def test_newer_release_puts_the_lock_files_the_read_job_compiled(tmp_path: Path):
    process, calls, _, _, _ = _run_bump(tmp_path, '0.54.0', '0.55.0')

    assert process.returncode == 0, process.stderr
    lock_puts = [call for call in calls if '-X PUT' in call and '/requirements.' in call]
    assert [call.split()[3] for call in lock_puts] == [
        'repos/fixture/repository/contents/src/pydantic_ai_harness/gh-aw/requirements.in',
        'repos/fixture/repository/contents/src/pydantic_ai_harness/gh-aw/requirements.txt',
    ]
    for name in ('requirements.in', 'requirements.txt'):
        request = json.loads((tmp_path / 'lock-puts' / f'{name}.json').read_text(encoding='utf-8'))
        assert request['branch'] == 'gh-aw-engine-pin-0.55.0'
        assert request['sha'] == 'lock-file-sha'
        assert base64.b64decode(request['content']).decode() == f'compiled {name}\n'


def test_a_release_without_a_compiled_lock_fails_before_writes(tmp_path: Path):
    process, calls, _, _, _ = _run_bump(tmp_path, '0.54.0', '0.55.0', lock_blob='')

    assert process.returncode != 0
    assert 'compiled no engine runtime lock' in process.stdout
    assert not any('-X PUT' in call or call.startswith('pr create ') or '/git/refs ' in call for call in calls)


@pytest.mark.parametrize('version', ['0.55.0rc1', '0.55.0.dev1', '0.55.0+local'])
def test_non_final_releases_do_not_call_gh(tmp_path: Path, version: str):
    process, calls, _, _, _ = _run_bump(tmp_path, '0.54.0', '0.55.0', tag=f'v{version}')

    assert process.returncode == 0, process.stderr
    assert calls == []


@pytest.mark.parametrize(('pinned', 'released'), [('bad', '0.55.0'), ('0.54.0', '0.55.0rc1')])
def test_unexpected_version_shape_fails_closed_before_writes(tmp_path: Path, pinned: str, released: str):
    process, calls, _, _, _ = _run_bump(tmp_path, pinned, released)

    assert process.returncode != 0
    assert 'numeric' in process.stderr.lower() or 'numeric' in process.stdout.lower()
    assert not any('-X PUT' in call or call.startswith('pr create ') or '/git/refs ' in call for call in calls)


PIN_PRS = (
    '40\tgh-aw-engine-pin-0.54.0\n'
    '41\tgh-aw-engine-pin-0.9.99\n'
    '42\tgh-aw-engine-pin-0.56.0\n'
    '43\tclai2-web-bundle\n'
    '44\tgh-aw-engine-pin-0.54.0-fix\n'
    '45\tgh-aw-engine-pin-0.55.0\n'
)


@pytest.mark.parametrize('existing_title', ['', 'Bump the gh-aw engine pin to `0.55.0`'])
def test_open_pin_bump_closes_the_app_pin_bumps_for_lower_versions(tmp_path: Path, existing_title: str):
    process, calls, _, _, _ = _run_bump(
        tmp_path, '0.53.0', '0.55.0', existing_title=existing_title, pin_prs=PIN_PRS, current_pr='45\n'
    )

    assert process.returncode == 0, process.stderr
    assert any(call.startswith('pr list --state open --head gh-aw-engine-pin-0.55.0 ') for call in calls)
    assert any(call.startswith('pr list --state open --app pydantic-docs ') for call in calls)
    assert [call for call in calls if call.startswith('pr close ')] == [
        'pr close 40 --comment Superseded by #45, which bumps the pin to `0.55.0`.',
        'pr close 41 --comment Superseded by #45, which bumps the pin to `0.55.0`.',
    ]


def test_no_open_pin_bump_for_the_release_closes_nothing(tmp_path: Path):
    process, calls, _, _, _ = _run_bump(
        tmp_path, '0.55.0', '0.55.0', pin_prs='40\tgh-aw-engine-pin-0.54.0\n42\tgh-aw-engine-pin-0.56.0\n'
    )

    assert process.returncode == 0, process.stderr
    assert any(call.startswith('pr list --state open --head gh-aw-engine-pin-0.55.0 ') for call in calls)
    assert not any(call.startswith(('pr list --state open --app ', 'pr close ')) for call in calls)

from __future__ import annotations

import subprocess
import sys
from collections.abc import Collection, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).parent))

import pyright_trend

REPO = 'pydantic/pydantic-ai'
NOW = datetime(2026, 11, 19, 6, 0, tzinfo=UTC)
WORKFLOW = Path(__file__).parents[1] / 'workflows' / pyright_trend.WORKFLOW_FILE


class FakeApi:
    """Serves `main` runs newest first, each finished a minute before the next, with the step's duration or none.

    Listing the jobs of a run in `unlisted` fails, as `gh api` does on an HTTP error.
    """

    def __init__(
        self,
        durations: Sequence[float | None],
        newest_finished: datetime = NOW,
        unlisted: Collection[int] = (),
        head_shas: Sequence[str] | None = None,
        conclusions: Sequence[str] | None = None,
    ) -> None:
        self.durations = durations
        self.newest_finished = newest_finished
        self.unlisted = unlisted
        self.head_shas = head_shas
        self.conclusions = conclusions
        self.calls: list[str] = []

    def __call__(self, arguments: Sequence[str]) -> list[str]:
        path = next(argument for argument in arguments if argument.startswith('repos/'))
        self.calls.append(path)
        if '/workflows/' in path:
            page = 1
            for param in path.partition('?')[2].split('&'):
                if param.startswith('page='):
                    page = int(param.removeprefix('page='))
            start = (page - 1) * pyright_trend.RUNS_LISTED
            end = start + pyright_trend.RUNS_LISTED
            # Assign descending run IDs so index 0 is the newest run, matching GitHub's ordering.
            total = len(self.durations)
            return [
                f'{total - index}\t{(self.newest_finished - timedelta(minutes=index)).isoformat()}'
                f'\t{self.head_shas[index] if self.head_shas is not None else f"sha-{index}"}'
                f'\t{self.conclusions[index] if self.conclusions is not None else "success"}'
                for index in range(start, min(end, total))
            ]
        run_id = int(path.split('/')[-2])
        index = len(self.durations) - run_id
        if index in self.unlisted:
            raise subprocess.CalledProcessError(1, ['gh', 'api', *arguments])
        seconds = self.durations[index]
        if seconds is None:
            return []
        return [
            f'2026-11-19T00:00:00Z\t{(datetime(2026, 11, 19, tzinfo=UTC) + timedelta(seconds=seconds)).isoformat()}'
        ]


def test_the_job_and_step_it_reads_exist_in_ci():
    workflow = TypeAdapter(dict[str | bool, object]).validate_python(
        yaml.safe_load(WORKFLOW.read_text(encoding='utf-8'))
    )
    jobs = TypeAdapter(dict[str, dict[str, object]]).validate_python(workflow['jobs'])
    [job] = [job for job in jobs.values() if job.get('name') == pyright_trend.JOB_NAME]
    steps = TypeAdapter(list[dict[str, object]]).validate_python(job['steps'])
    assert pyright_trend.STEP_NAME in [step.get('name') for step in steps]


@pytest.fixture
def outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('GITHUB_REPOSITORY', REPO)
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(tmp_path / 'summary.md'))
    monkeypatch.setenv('GITHUB_OUTPUT', str(tmp_path / 'output'))
    return tmp_path


@pytest.mark.parametrize(
    ('newer', 'expected'),
    [
        pytest.param(300.0, 'true', id='slower'),
        pytest.param(299.0, 'false', id='just-under'),
    ],
)
def test_a_newer_median_at_one_and_a_half_times_the_older_one_reports_a_slowdown(
    outputs: Path, newer: float, expected: str
):
    # The newest run of each window is an outlier, which the medians ignore.
    api = FakeApi([1000.0, *[newer] * 19, 400.0, *[200.0] * 19])

    assert pyright_trend.main(api, NOW) == 0

    assert (outputs / 'output').read_text() == f'slower={expected}\n'
    assert f'median {newer:.0f}s over the newest 20' in (outputs / 'summary.md').read_text()


def test_runs_that_skipped_the_step_are_left_out(outputs: Path):
    api = FakeApi([300.0, None, *[300.0] * 19, *[None] * 3, *[200.0] * 20])

    pyright_trend.main(api, NOW)

    assert (outputs / 'output').read_text() == 'slower=true\n'
    assert len(api.calls) == 1 + 44


def test_a_run_whose_jobs_github_does_not_list_is_left_out(outputs: Path):
    api = FakeApi([300.0, 300.0, *[300.0] * 19, *[200.0] * 20], unlisted={1})

    pyright_trend.main(api, NOW)

    assert (outputs / 'output').read_text() == 'slower=true\n'
    assert (
        'GitHub did not list the jobs of 1 `main` run(s), which were left out.' in (outputs / 'summary.md').read_text()
    )


def test_runs_github_does_not_list_that_leave_too_few_fail_the_check(outputs: Path):
    api = FakeApi([*[300.0] * 20, *[200.0] * 20], unlisted=range(1, 40))

    assert pyright_trend.main(api, NOW) == 1

    assert (outputs / 'output').read_text() == 'slower=false\n'
    assert 'GitHub did not list the jobs of 39 of the newest 40 `main` runs' in (outputs / 'summary.md').read_text()


def test_too_few_runs_with_the_step_are_not_judged(outputs: Path):
    api = FakeApi([*[300.0] * 20, *[None] * 10, *[200.0] * 19])

    pyright_trend.main(api, NOW)

    assert (outputs / 'output').read_text() == 'slower=false\n'
    assert 'Only 39 of the newest 49 `main` runs' in (outputs / 'summary.md').read_text()


def test_a_window_whose_newest_run_is_older_than_fresh_for_is_not_judged(outputs: Path):
    api = FakeApi([*[300.0] * 20, *[200.0] * 20], newest_finished=NOW - timedelta(minutes=151))

    pyright_trend.main(api, NOW)

    assert (outputs / 'output').read_text() == 'slower=false\n'
    assert len(api.calls) == 1


def test_no_main_runs_are_not_judged(outputs: Path):
    api = FakeApi([])

    pyright_trend.main(api, NOW)

    assert (outputs / 'output').read_text() == 'slower=false\n'
    assert 'No `main` run finished in the last 150 minutes' in (outputs / 'summary.md').read_text()
    assert len(api.calls) == 1


def test_duplicate_head_sha_repeats_are_skipped_and_freshness_uses_oldest_run(outputs: Path):
    # Newer repeat runs on the head commit finished recently, but the oldest run that actually
    # tested it finished 155 minutes ago (past FRESH_FOR), so no `/jobs` calls should be made.
    head_shas = ['head'] * 156 + [f'sha-{i}' for i in range(40)]
    durations: list[float | None] = [None] * 155 + [300.0] + [200.0] * 40
    api = FakeApi(durations, newest_finished=NOW, head_shas=head_shas)

    assert pyright_trend.main(api, NOW) == 0

    assert (outputs / 'output').read_text() == 'slower=false\n'
    assert 'No `main` run finished in the last 150 minutes' in (outputs / 'summary.md').read_text()
    assert not any('/jobs' in call for call in api.calls)
    assert len(api.calls) == 2


def test_paginates_past_idle_repeats_to_fill_both_windows(outputs: Path):
    # 40 tested commits each repeated 3 times (120 runs) pushes the older window onto page 2,
    # with one commit straddling the page 1 / page 2 boundary and one cancelled run on page 1.
    head_shas: list[str] = []
    durations: list[float | None] = []
    conclusions: list[str] = []
    # Keep the newest commit's oldest run inside FRESH_FOR (finished 2 minutes ago).
    head_shas.extend(['head', 'head', 'head'])
    durations.extend([None, None, 300.0])
    conclusions.extend(['success', 'cancelled', 'success'])
    for commit in range(1, 20):
        head_shas.extend([f'new-{commit}'] * 3)
        durations.extend([None, None, 300.0])
        conclusions.extend(['success', 'success', 'success'])
    for commit in range(20):
        head_shas.extend([f'old-{commit}'] * 3)
        durations.extend([None, None, 200.0])
        conclusions.extend(['success', 'success', 'success'])
    api = FakeApi(durations, newest_finished=NOW, head_shas=head_shas, conclusions=conclusions)

    assert pyright_trend.main(api, NOW) == 0

    assert (outputs / 'output').read_text() == 'slower=true\n'
    list_calls = [call for call in api.calls if '/workflows/' in call]
    job_calls = [call for call in api.calls if '/jobs' in call]
    assert len(list_calls) == 2
    assert 'page=1' in list_calls[0] and 'page=2' in list_calls[1]
    assert len(job_calls) == 2 * pyright_trend.WINDOW


def test_paginates_past_page_one_even_with_over_forty_commits_when_some_skipped_pyright(outputs: Path):
    # Page 1 holds 100 runs across 41 distinct commits (5 skipped Pyright, leaving only 36 durations);
    # pagination must continue to page 2 to collect all `2 * WINDOW` (40) durations.
    head_shas: list[str] = ['head']
    durations: list[float | None] = [300.0]
    for i in range(5):
        head_shas.append(f'skip-{i}')
        durations.append(None)
    for i in range(29):
        head_shas.extend([f'mid-{i}'] * 3)
        durations.extend([None, None, 300.0 if i < 19 else 200.0])
    head_shas.extend(['mid-29'] * 2)
    durations.extend([None, 200.0])
    for i in range(5):
        head_shas.append(f'old-a-{i}')
        durations.append(200.0)
    assert len(head_shas) == pyright_trend.RUNS_LISTED
    assert len(set(head_shas)) == 41
    # Page 2 supplies the remaining 4 durations (plus 1 extra commit).
    for i in range(5):
        head_shas.append(f'old-b-{i}')
        durations.append(200.0)

    api = FakeApi(durations, newest_finished=NOW, head_shas=head_shas)

    assert pyright_trend.main(api, NOW) == 0

    assert (outputs / 'output').read_text() == 'slower=true\n'
    list_calls = [call for call in api.calls if '/workflows/' in call]
    assert len(list_calls) == 2
    assert 'page=1' in list_calls[0] and 'page=2' in list_calls[1]

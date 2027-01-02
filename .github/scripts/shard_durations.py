"""Split sharded test jobs by measured durations, and report the tests a change made slow.

Every sharded test job stores the durations of the tests it ran (`pytest --store-durations
--clean-durations`) and uploads them as an artifact named `<prefix><shard>`.

- `fetch`, run by `test-durations-baseline` when it finds no cached baseline, merges those artifacts
  from the newest `main` run for each prefix that had uploaded all its shards when this run was
  created, so the split follows the suite as it is now instead of a committed file that drifts.
  Every shard then reads that one file, so they all agree on the split even when the API fails (the
  file is then empty). It reports the number of failed prefixes as the `errors` step output, so a
  `main` run caches only a baseline that no failure emptied.
- `select` assigns whole test modules to shards by those durations (by source size without them) and
  writes an ignore file of the other shards' paths for pytest's `--shard-ignore-file` option.
- `report` compares a shard's measured durations with the baseline and lists, in the job summary, new
  tests that take a while and tests that got much slower.
"""

from __future__ import annotations

import argparse
import heapq
import io
import json
import os
import re
import statistics
import subprocess
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

Durations = dict[str, float]
GhApi = Callable[[str], bytes]

WORKFLOW_FILE = 'ci.yml'
# How many `main` runs back to look for one that uploaded every shard's durations. A run on a commit an
# earlier run tested uploads none; merge-group runs are not read, as they can carry code that never merges.
MAX_CANDIDATE_RUNS = 100
MAX_RUN_PAGES = 5
# Cap fallback scanning to the 5 newest completed successful contiguous runs: enough to look past a
# streak of partial runs on `main` to find a full-suite baseline during a shard-count change.
MAX_FALLBACK_CANDIDATES = 5
NEW_TEST_MIN_SECONDS = 1.0
SLOWDOWN_FACTOR = 2.0
SLOWDOWN_MIN_SECONDS = 1.0
REPORT_ROW_LIMIT = 30


def gh_api(path: str, *, show_rate_limit: bool = False) -> bytes:
    """Call the GitHub REST API through the `gh` CLI, which authenticates with `GH_TOKEN`.

    `show_rate_limit` also prints the response's `x-ratelimit-*` headers: which budget the call drew
    from, and how much of it is left.
    """
    response = subprocess.run(
        ['gh', 'api', *(['--include'] if show_rate_limit else []), path], check=True, capture_output=True
    ).stdout
    if not show_rate_limit:
        return response
    head, body = re.split(rb'\r?\n\r?\n', response, maxsplit=1)
    headers = {
        name.strip().lower(): value.strip()
        for name, _, value in (line.partition(':') for line in head.decode().splitlines())
    }
    reset = headers.get('x-ratelimit-reset', '')
    if reset.isdigit():
        reset = datetime.fromtimestamp(int(reset), UTC).isoformat()
    print(
        'REST rate limit:',
        *(f'{name}={headers.get(f"x-ratelimit-{name}")}' for name in ('resource', 'limit', 'remaining', 'used')),
        f'reset={reset}',
    )
    return body


@dataclass
class CachedApi:
    responses: dict[str, bytes] = field(default_factory=dict[str, bytes])
    failures: dict[str, OSError | subprocess.CalledProcessError] = field(
        default_factory=dict[str, OSError | subprocess.CalledProcessError]
    )

    def __call__(self, path: str) -> bytes:
        # Share REST responses and failures across prefixes for this invocation only.
        if path in self.failures:
            raise self.failures[path]
        if path not in self.responses:
            try:
                # The first response also shows which rate-limit budget the token draws from.
                self.responses[path] = gh_api(path, show_rate_limit=not self.responses)
            except (OSError, subprocess.CalledProcessError) as exc:
                self.failures[path] = exc
                raise
        return self.responses[path]


def _read_durations_zip(content: bytes) -> Durations:
    durations: Durations = {}
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for member in archive.namelist():
            if member.endswith('.json'):
                durations.update(json.loads(archive.read(member)))
    return durations


def _merge_artifacts(api: GhApi, repo: str, artifacts: Sequence[Mapping[str, Any]]) -> Durations:
    durations: Durations = {}
    for artifact in sorted(artifacts, key=lambda artifact: str(artifact['name'])):
        durations.update(_read_durations_zip(api(f'repos/{repo}/actions/artifacts/{artifact["id"]}/zip')))
    return durations


def _contiguous_shard_count(artifacts: Sequence[Mapping[str, Any]], prefix: str) -> int:
    """Return `k` when `artifacts` cover shards `1..k` contiguously for `prefix`, else `0`."""
    numbers: set[int] = set()
    for artifact in artifacts:
        suffix = str(artifact['name']).removeprefix(prefix)
        if not suffix.isdigit():
            return 0
        numbers.add(int(suffix))
    return len(numbers) if numbers and numbers == set(range(1, len(numbers) + 1)) else 0


def _list_run_artifacts(api: GhApi, repo: str, run_id: int) -> list[dict[str, Any]]:
    """List every artifact of `run_id`, paginating past GitHub's 100-item page limit."""
    artifacts: list[dict[str, Any]] = []
    page = 1
    while True:
        query = f'?per_page=100&page={page}' if page > 1 else '?per_page=100'
        data: dict[str, Any] = json.loads(api(f'repos/{repo}/actions/runs/{run_id}/artifacts{query}'))
        batch: list[dict[str, Any]] = data.get('artifacts', [])
        artifacts.extend(batch)
        total_count = data.get('total_count')
        if len(batch) < 100 or (isinstance(total_count, int) and len(artifacts) >= total_count):
            return artifacts
        page += 1


def _is_completed_result(run: Mapping[str, object]) -> bool:
    return run.get('status') == 'completed' and run.get('conclusion') in ('success', 'failure')


def fetch(repo: str, prefix: str, shards: int, before: str, api: GhApi = gh_api) -> tuple[int, Durations] | None:
    """The merged durations of the newest scheduled `main` run created before `before` that uploaded all `shards`.

    A run created before this one has either uploaded its artifacts or is still running; requiring all
    `shards` of them skips the latter, so a re-run (which keeps the run's creation time) picks the same
    baseline. When a shard count increases before `main` has uploaded the new count, falls back to the
    newest completed successful `main` run with the largest total duration-artifact bytes across
    contiguous `1..k` shards, so shard balancing keeps using a full measured baseline through the
    transition rather than a narrower `harness_only` run without downloading rejected candidates' zips.
    """
    wanted = {f'{prefix}{shard}' for shard in range(1, shards + 1)}
    # Keep recent completed successful contiguous runs in case no run has all `shards` yet, including
    # multiple runs with the same shard count (e.g. a newer `harness_only` run and an older full run).
    fallback_candidates: list[tuple[int, list[dict[str, Any]]]] = []
    deferred: list[dict[str, Any]] = []
    for page in range(1, MAX_RUN_PAGES + 1):
        query = f'?branch=main&event=schedule&created=%3C{before}&per_page={MAX_CANDIDATE_RUNS}'
        if page > 1:
            query += f'&page={page}'
        runs: dict[str, list[dict[str, Any]]] = json.loads(
            api(f'repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs{query}')
        )
        batch = runs.get('workflow_runs', [])
        has_more = len(batch) == MAX_CANDIDATE_RUNS and page < MAX_RUN_PAGES
        candidates = deferred + batch
        # For each `head_sha`, only the oldest completed success/failure run ran the suite and
        # uploaded artifacts; newer scheduled runs on the same commit repeat its result with none.
        oldest_completed_idx: dict[str, int] = {}
        last_completed_sha: str | None = None
        for idx, run in enumerate(candidates):
            sha = run.get('head_sha')
            if isinstance(sha, str) and sha and _is_completed_result(run):
                oldest_completed_idx[sha] = idx
                last_completed_sha = sha
        if has_more and last_completed_sha is not None:
            cutoff = oldest_completed_idx[last_completed_sha]
            ready, deferred = candidates[:cutoff], candidates[cutoff:]
        else:
            ready, deferred = candidates, []
        for idx, run in enumerate(ready):
            sha = run.get('head_sha')
            if isinstance(sha, str) and sha and _is_completed_result(run) and idx < oldest_completed_idx[sha]:
                continue
            artifacts = [
                artifact
                for artifact in _list_run_artifacts(api, repo, run['id'])
                if artifact['name'].startswith(prefix) and not artifact.get('expired')
            ]
            if wanted <= {artifact['name'] for artifact in artifacts}:
                return run['id'], _merge_artifacts(api, repo, artifacts)
            if (
                len(fallback_candidates) < MAX_FALLBACK_CANDIDATES
                and run.get('status') == 'completed'
                and run.get('conclusion') == 'success'
                and _contiguous_shard_count(artifacts, prefix) > 0
            ):
                fallback_candidates.append((run['id'], artifacts))
        if not has_more:
            break
    if fallback_candidates:
        # Pick the candidate with the largest total artifact bytes (a full run's duration zips are
        # several times larger than a `harness_only` run's, even with the same shard count) so only
        # the winning run's zips are downloaded and merged. Ties keep the newest run.
        run_id, artifacts = max(
            fallback_candidates,
            key=lambda candidate: sum(int(artifact.get('size_in_bytes', 0)) for artifact in candidate[1]),
        )
        return run_id, _merge_artifacts(api, repo, artifacts)
    return None


def find_test_modules(root: Path, exclude: Sequence[str], path: str = 'tests') -> list[str]:
    """Every tracked `test_*.py` module under `path` and outside `exclude`, as a repo-relative POSIX path."""
    tracked = subprocess.run(
        ['git', 'ls-files', '-z', path], cwd=root, check=True, capture_output=True, text=True
    ).stdout.split('\0')
    excluded_files = {item.rstrip('/') for item in exclude}
    excluded_dirs = tuple(item.rstrip('/') + '/' for item in exclude)
    return sorted(
        p
        for p in tracked
        if PurePosixPath(p).name.startswith('test_')
        and p.endswith('.py')
        and p not in excluded_files
        and not p.startswith(excluded_dirs)
    )


def module_weights(modules: Sequence[str], durations: Mapping[str, float], root: Path) -> dict[str, float]:
    """Each module's measured seconds; a module the baseline has not seen counts as the median one.

    Without a baseline, every module weighs its source size.
    """
    if not durations:
        return {path: float((root / path).stat().st_size) for path in modules}
    measured: dict[str, float] = {}
    for test, seconds in durations.items():
        path = test.split('::', 1)[0]
        measured[path] = measured.get(path, 0.0) + seconds
    known = [measured[path] for path in modules if path in measured]
    fallback = statistics.median(known) if known else 1.0
    return {path: measured.get(path, fallback) for path in modules}


def assign(weights: Mapping[str, float], shards: int) -> list[list[str]]:
    """Spread whole modules across `shards`, heaviest first onto the lightest shard.

    Splitting by module rather than by test (as `pytest-split` does) means a shard never imports the
    other shards' modules: with `pytest-split` every worker of every shard collects the whole suite and
    then deselects most of it. Ties break on the path, so every shard computes the same assignment from
    the same inputs and each module runs exactly once.
    """
    totals = [(0.0, shard) for shard in range(shards)]
    assigned: list[list[str]] = [[] for _ in range(shards)]
    for path in sorted(weights, key=lambda path: (-weights[path], path)):
        total, shard = heapq.heappop(totals)
        assigned[shard].append(path)
        heapq.heappush(totals, (total + weights[path], shard))
    return assigned


def compact_ignored(kept: Sequence[str], ignored: Sequence[str], root_path: str = 'tests') -> list[str]:
    """Collapse ignored modules under subdirectories with no kept modules into directory entries.

    Skipping an entire unowned subdirectory stops pytest from walking its files and importing its
    `conftest.py` during collection, while never pruning any ancestor of a kept module.
    """
    min_depth = len(PurePosixPath(root_path.rstrip('/')).parts) + 1
    kept_dirs: set[PurePosixPath] = set()
    for path in kept:
        kept_dirs.update(PurePosixPath(path).parents)
    compacted: set[str] = set()
    for path in ignored:
        ancestors = [d for d in reversed(PurePosixPath(path).parents) if len(d.parts) >= min_depth]
        unowned = next((d for d in ancestors if d not in kept_dirs), None)
        compacted.add(unowned.as_posix() if unowned is not None else path)
    return sorted(compacted)


@dataclass(frozen=True)
class Report:
    new: list[tuple[str, float]]
    slower: list[tuple[str, float, float]]


def compare(baseline: Mapping[str, float], current: Mapping[str, float]) -> Report:
    new = sorted(
        (
            (test, seconds)
            for test, seconds in current.items()
            if test not in baseline and seconds >= NEW_TEST_MIN_SECONDS
        ),
        key=lambda row: -row[1],
    )
    slower = sorted(
        (
            (test, baseline[test], seconds)
            for test, seconds in current.items()
            if test in baseline
            and seconds >= SLOWDOWN_FACTOR * baseline[test]
            and seconds - baseline[test] >= SLOWDOWN_MIN_SECONDS
        ),
        key=lambda row: row[1] - row[2],
    )
    return Report(new=new, slower=slower)


def render(report: Report, title: str) -> str:
    if not report.new and not report.slower:
        return ''
    lines = [f'### Test durations: {title}', '']
    if report.new:
        lines += [
            f'New tests taking at least {NEW_TEST_MIN_SECONDS:g}s:',
            '',
            '| Test | Seconds |',
            '| --- | ---: |',
            *(f'| `{test}` | {seconds:.1f} |' for test, seconds in report.new[:REPORT_ROW_LIMIT]),
            '',
        ]
        if len(report.new) > REPORT_ROW_LIMIT:
            lines += [f'...and {len(report.new) - REPORT_ROW_LIMIT} more.', '']
    if report.slower:
        lines += [
            f'Tests at least {SLOWDOWN_FACTOR:g}x and {SLOWDOWN_MIN_SECONDS:g}s slower than on `main`:',
            '',
            '| Test | `main` | Now |',
            '| --- | ---: | ---: |',
            *(f'| `{test}` | {before:.1f} | {after:.1f} |' for test, before, after in report.slower[:REPORT_ROW_LIMIT]),
            '',
        ]
        if len(report.slower) > REPORT_ROW_LIMIT:
            lines += [f'...and {len(report.slower) - REPORT_ROW_LIMIT} more.', '']
    lines += ['Durations include setup and teardown; one-off slowdowns can be runner noise.', '']
    return '\n'.join(lines)


def _load(path: Path) -> Durations:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    fetch_parser = subparsers.add_parser('fetch', help="Fetch the latest `main` run's per-test durations.")
    fetch_parser.add_argument(
        '--prefix', action='append', required=True, help='Artifact name prefix; repeat with --shards and --output.'
    )
    fetch_parser.add_argument('--shards', action='append', type=int, required=True)
    fetch_parser.add_argument('--output', action='append', type=Path, required=True)

    select_parser = subparsers.add_parser(
        'select', help="Write the compacted ignore file read by pytest's `--shard-ignore-file` option."
    )
    select_parser.add_argument('--durations', type=Path, required=True)
    select_parser.add_argument('--shards', type=int, required=True)
    select_parser.add_argument('--shard', type=int, required=True, help='1-based.')
    select_parser.add_argument(
        '--exclude', action='append', default=[], help='A directory or module pytest ignores anyway.'
    )
    select_parser.add_argument('--path', default='tests', help='The directory whose test modules to split.')
    select_parser.add_argument(
        '--ignore-file',
        type=Path,
        required=True,
        help='Write compacted ignored paths (one per line) to this file for pytest `--shard-ignore-file`.',
    )

    report_parser = subparsers.add_parser('report', help='Summarize new slow tests and slowdowns against a baseline.')
    report_parser.add_argument('--baseline', type=Path, required=True)
    report_parser.add_argument('--current', type=Path, required=True)
    report_parser.add_argument('--title', required=True)

    args = parser.parse_args(argv)
    if args.command == 'fetch':
        if not len(args.prefix) == len(args.shards) == len(args.output):
            parser.error('each --prefix needs one --shards and one --output')
        api = CachedApi()
        errors = 0

        # Balancing is an optimization: never fail the run over it. An empty baseline splits by size.
        for prefix, shards, output in zip(args.prefix, args.shards, args.output):
            durations: Durations = {}
            try:
                repo = os.environ['GITHUB_REPOSITORY']
                this_run = json.loads(api(f'repos/{repo}/actions/runs/{os.environ["GITHUB_RUN_ID"]}'))
                found = fetch(repo, prefix, shards, before=this_run['created_at'], api=api)
            except (KeyError, OSError, subprocess.CalledProcessError, ValueError, zipfile.BadZipFile) as exc:
                errors += 1
                print(f'::warning::Could not fetch `{prefix}*` test durations, splitting by module size: {exc!r}')
            else:
                if found is None:
                    print(f'No `main` run has `{prefix}*` durations yet; splitting by module size.')
                else:
                    run_id, durations = found
                    print(f'Fetched `{prefix}*` durations of {len(durations)} tests from run {run_id}.')
            output.write_text(json.dumps(durations, sort_keys=True), encoding='utf-8')
        if output_path := os.environ.get('GITHUB_OUTPUT'):
            with open(output_path, 'a', encoding='utf-8') as f:
                f.write(f'errors={errors}\n')
        return 0

    if args.command == 'select':
        root = Path.cwd()
        durations = _load(args.durations)
        weights = module_weights(find_test_modules(root, args.exclude, args.path), durations, root)
        assigned = assign(weights, args.shards)
        unit = 's' if durations else ' bytes of source (no durations baseline)'
        for shard, paths in enumerate(assigned, start=1):
            marker = '*' if shard == args.shard else ' '
            total = sum(weights[path] for path in paths)
            print(f'{marker} shard {shard}: {len(paths)} modules, estimated {total:.0f}{unit}', file=sys.stderr)
        shard_index: int = args.shard - 1
        kept_paths = assigned[shard_index]
        ignored_paths = [path for shard, paths in enumerate(assigned) if shard != shard_index for path in paths]
        compacted = compact_ignored(kept_paths, ignored_paths, args.path)
        args.ignore_file.write_text('\n'.join(compacted) + ('\n' if compacted else ''), encoding='utf-8')
        return 0

    baseline = _load(args.baseline)
    if not baseline:
        print('No baseline durations to compare with.')
        return 0
    summary = render(compare(baseline, _load(args.current)), args.title)
    print(summary or 'No new slow tests or slowdowns.')
    if summary and (summary_path := os.environ.get('GITHUB_STEP_SUMMARY')):
        with open(summary_path, 'a', encoding='utf-8') as f:
            f.write(summary + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())

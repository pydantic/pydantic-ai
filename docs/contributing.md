---
description: "How to contribute to Pydantic AI: agree an approach before opening a PR, what to expect in review, dev setup and tests, and rules for adding model providers."
---

We'd love you to contribute to Pydantic AI!

## How we work — the short version {#how-we-work-the-short-version}

Pydantic AI is maintained by a small team. We set our own priorities based on what benefits the most users, and we work through issues and PRs in that order — not in the order they arrive.

- **Found a bug?** Open an issue with a clear description and a minimal reproducible example. Including a [Logfire](https://logfire.pydantic.dev/) trace link helps us debug dramatically faster.
- **Want a feature or API change?** Open an issue describing the problem you're solving. Do not start with code.
- **Want to help build a feature?** Say so on the issue, or come to `#pydantic-ai` on [Pydantic Slack](https://logfire.pydantic.dev/docs/join-slack/). Offering to implement something is itself a vote for its priority, and it is how you become a "champion", which the next section explains.
- **Have a fix or code to share?** For anything beyond a trivial fix, become a champion on the issue first and get a maintainer's agreement on the approach. We mostly do not want a PR before that. **On an issue you filed yourself**, that agreement is the gate and you do not need to wait to be assigned as well. **On an issue someone else filed**, ask to be assigned before you open the PR: our automation closes an unassigned PR on another person's issue, unless it only touches docs.

The rest of this page explains why we work this way and what to expect.

## Before you write code

For anything non-trivial, align with a maintainer on the approach before writing code. A pre-aligned PR is much faster to land than one we're seeing cold.

### Trivial fixes

Typos, broken links, small doc improvements, obvious one-line fixes: just open a PR. No issue needed.

### Bug fixes

If the fix could reasonably go more than one way, or you're unsure it's actually a bug: open an issue first. Include a minimal reproducible example and ideally a [Logfire trace link](https://logfire.pydantic.dev/) showing the problem. For well-scoped bugs, we may generate a fix internally — the most valuable thing you can do is file a clear report and then validate that the fix works for your use case.

### Features, integrations, or API changes

Before writing code, ask whether the change needs to live in core at all. Most new agent behaviors belong in [**Pydantic AI Harness**](harness/index.md), the official capability SDK (`src/pydantic_ai_harness` in this repo), not in core. Pydantic AI core is for the agent loop, model providers, and capabilities that require model-specific support or are fundamental to the agent experience. Standalone capabilities — guardrails, memory, context management, file system access, etc. — belong in the harness, where they can iterate faster. See [What goes where?](https://pydantic.dev/docs/ai/harness/#when-do-you-need-the-harness) for the full distinction.

**If your idea is a capability**, open a [feature request](https://github.com/pydantic/pydantic-ai/issues/new?template=feature-request.yaml) for Pydantic AI Harness. You can also publish capabilities as your own package using the `pydantic-ai-<name>` convention — see [Publishing capability packages](extensibility.md#publishing-capability-packages). Once a capability has real users and a stable API, we can talk about upstreaming to harness or core.

If it does belong in core:

1. **Search first.** If an existing issue covers your need, comment there. If the closest match is only related, open a new issue and link it.
2. **Describe the problem, not just the solution.** Tell us what you're building, what's blocking you, and what you've tried. This context matters more than code.
3. **Propose a plan before building.** Post a short plan on the issue, or open a draft PR with just a `PLAN.md`. For larger features, we do short video calls with contributors to iterate on the design — a 20-minute call often saves weeks of async review cycles.
4. **Become a champion, then open the PR.** The gate is the conversation, not the assignment: we mostly do not want a PR until someone has championed the issue and a maintainer has agreed on the approach.

    Our automation holds you to that conversation: if you open a PR for an issue **someone else** filed, the guard closes it unless that issue is assigned to you, so once we have agreed on the approach, ask on the issue or on Slack and we will assign it. For an issue you filed yourself, a maintainer comment, label or assignment is enough. A PR that only touches documentation is exempt from the assignment check altogether. Either way, a PR that arrives before the discussion is the case this is meant to catch.

!!! warning
    Writing a large feature PR without prior alignment is the most common way for a contribution to stall or be closed.

## Champions

A "champion" is someone who needs a feature, has context on the problem, and is willing to invest time to help us get it right. If you want to champion a feature:

- Tell us on the issue, or in `#pydantic-ai` on [Pydantic Slack](https://logfire.pydantic.dev/docs/join-slack/), which is where this conversation goes fastest: what you're building, why you need this, and what you can contribute (domain knowledge, testing, validation).
- We prioritize features where one or more champions with production use cases have stepped up. Offering to implement one counts toward that, whether or not you end up writing the code. A feature with no champion stays in the backlog until either we prioritize it ourselves or someone with real context shows up.
- Being a champion doesn't mean writing the code. It means shaping the plan and validating the result. For significant features, we'll set up a call to iterate on the design together.

Champions are credited as co-authors when the feature ships.

## What to expect during review

### We review PRs in our priority order, not submission order

We do not automatically triage every new PR. PRs on issues we have not pre-aligned on are not in our review queue, regardless of how well written they are. If no maintainer has agreed to the change on an issue, assume we have not seen your PR.

Even for PRs with code we've previously engaged with: we treat all contributed code as a starting point, not a finished product. We review and prioritize PRs based on the feature's importance to the project, not on how much effort went into the code. This is a change from how open source traditionally worked, and we'd rather be honest about it than leave PRs sitting with no signal.

**If you want to know where your PR stands**, the best thing to do is ping `#pydantic-ai` on [Pydantic Slack](https://logfire.pydantic.dev/docs/join-slack/).

### We may rewrite or supersede your code

We treat contributed code as illustrative: a starting point that shows the proposed change and proves the approach works, not the final form we merge. The most useful thing you can give us for a non-trivial change is a plan plus a working example — not a polished, merge-ready implementation.

On any PR, we may push commits to your branch, open a follow-up PR that supersedes yours, or rewrite from scratch. For security reasons, we lean toward rewriting contributed code rather than merging as-is. You will still be credited as the original author.

Please don't spend effort chasing green CI, addressing every automated review comment, or rebasing for merge conflicts on a PR we haven't pre-aligned on. If we take the change forward, that polish gets thrown away when we rewrite. Get the approach working, then stop and ping us on Slack.

Do not force-push updates to an open PR. Rewriting its commits invalidates previous reviews; push follow-up commits instead. We will squash them when merging.

### Automated review

PRs also receive automated reviews. They add to a maintainer's review; they don't replace it:

- When a maintainer requests it, douwebot checks a PR against the repository's guidelines and looks for bugs it can find by reading the code. It doesn't run your code. A PR labeled `size: M` or larger needs a douwebot approval with no findings on its latest commit before it can merge.
- pydanty runs code to review a PR, when a maintainer requests it.
- Other bots' comments are advisory.
- A bot approval does not mean your PR is ready to merge. A maintainer still reviews it.
- A bot finding is not the final word. If you disagree, reply on its thread, and a maintainer will decide.
- If automated review is generating noise on your PR, tell us. We use that feedback to retune the tooling.

### Priority

We receive far more contributions than we can review, and we focus where it has the most impact. We cannot promise to get to every PR, even good ones, and we'd rather say so up front than leave your work open indefinitely with no signal.

How we weigh priorities:

- **User demand** -- features that more users need get priority. Champion-backed features with production use cases outrank speculative additions, and someone offering to implement a feature is a demand signal we count.
- **Provider significance** -- work that affects frontier providers (Anthropic, OpenAI, Google) or providers we know are heavily used gets priority. A model integration for a niche provider will wait; a fix for Anthropic won't.
- **Roadmap alignment** -- features that align with our current focus areas get priority. Right now that includes the capabilities/hooks API, provider-adaptive tools, and the [Pydantic AI Harness](harness/index.md) capability SDK.
- **Capabilities over core** -- features that could live as a [capability](capabilities/overview.md) should go to [Pydantic AI Harness](harness/index.md) or ship as your own package — that's often the fastest path. Once it has traction, come back and we can talk about upstreaming.

## If your PR or issue has gone quiet

1. Ping `#pydantic-ai` on [Pydantic Slack](https://logfire.pydantic.dev/docs/join-slack/) with a link.
2. Say what you need: "Can you take a look?", "I'm blocked — is this on your radar?", or "Should I close this?" are all fine.
3. If you've been waiting weeks without any human response, flag it. That's a process failure on our side and we want to know.

## Installation and Setup

Clone your fork and cd into the repo directory

```bash
git clone git@github.com:<your username>/pydantic-ai.git
cd pydantic-ai
```

[Install `uv`](https://docs.astral.sh/uv/getting-started/installation/). The minimum supported `uv` version is set by `tool.uv.required-version` in the repository's [`pyproject.toml`](https://github.com/pydantic/pydantic-ai/blob/main/pyproject.toml).

Install `pydantic-ai`, all dependencies, and pre-commit hooks. If `pre-commit` is not available, this also installs it with `uv`:

```bash
make install
```

## Running Tests etc.

We use `make` to manage most commands you'll need to run.

For details on available commands, run:

```bash
make help
```

To run code formatting, linting, static type checks, and tests with coverage report generation, run:

```bash
make
```

### Type checking

`make typecheck` runs Pyright over every file in the project. Pre-commit does not run Pyright: CI
runs the full check on every pull request that touches something Pyright reads, and on every merge
group, push to `main` and tag. Locally, type-check the files you changed:

```bash
PYRIGHT_PYTHON_IGNORE_WARNINGS=1 uv run pyright path/to/file.py
```

`make typecheck-changed` checks only the files whose content changed since Pyright last passed plus
everything that transitively imports them, but its fallbacks below can check nearly every file, so
prefer targeted runs while iterating. It records what passed under your git directory, so the record
is per-worktree and never committed. CI runs the same target, and there it checks everything:
GitHub Actions always sets `CI`, and on seeing it `make typecheck-changed` narrows nothing and hands
the whole project to `make typecheck-pyright`. On a pull request and in the merge queue, CI first
runs that target with [pyright-rs](https://github.com/dsfaccini/pyright-rs), a Rust port of
Pyright's command-line check, and runs Pyright whenever pyright-rs fails, cannot be installed, or
ports a Pyright version other than the one `uv.lock` pins. A push to `main` or of a tag runs Pyright
alone. The `PYRIGHT` variable names the command the target runs, so
`make typecheck-pyright PYRIGHT=path/to/pyright-rs` repeats that check locally.

Locally it follows the imports Pyright resolves statically, and never checks a file under `tests/`
that did not itself change since the run it recorded. Tests are two thirds of the project's lines
and most of them import `pydantic_ai`, so checking them here would put the whole project back on the
command line for any change to the library; CI is the gate for a source change that breaks a test
file's typing.

It gives up on narrowing whenever something could leave that set incomplete: a first run; a new
Pyright or Python version, including one asked for through `PYRIGHT_PYTHON`; a change to
`pyproject.toml`, `uv.lock` or the `Makefile`; an import that would now resolve to a different file
or a new top-level module that could shadow an installed one; or a change reaching more than half the
project. It then runs Pyright over every tracked file Pyright reports on, minus the `tests/` files
that did not change; a first run has no record to compare them against, so it checks all of them.
Only three things hand the whole project to `make typecheck-pyright`: `CI`, an interpreter older
than Python 3.11, which is what it needs to read `pyproject.toml`, and a Pyright configuration it
cannot reproduce.

A full run is single-process unless `PYRIGHT_THREADS` or `PYRIGHT_PARTS` says otherwise. When CI
runs Pyright, it sets `PYRIGHT_PARTS` to `2` on merge groups and pushes, and `PYRIGHT_THREADS` to `3`
on pull requests.
`PYRIGHT_THREADS` turns on Pyright's parallel check phase, which reaches the same diagnostics in less
wall time: `auto` is up to one worker per logical core, and a positive integer caps them. Only
`make typecheck-pyright` reads it, so `make typecheck-changed` picks it up only on a run that hands
the whole project over: `CI`, an interpreter older than Python 3.11, or a Pyright configuration it
cannot reproduce. A run it narrows, or runs itself over the reduced set, stays single-process.

```bash
export PYRIGHT_THREADS=auto
```

Export it rather than setting it per command, so every `make typecheck` picks it up. Every worker is
a full Node process, so they pay for themselves only on a machine with the memory to hold them; one
already near its limit swaps and comes out slower than the default. Unset the variable or set it to
`1` to go back to a single process: anything Pyright cannot read as a positive integer, `0` and
`off` included, means `auto`.

`PYRIGHT_PARTS` checks the root project in that many runs, one after the other, each over a
consecutive slice of Pyright's file list, so no single process holds every file's types. Each run is
single-process unless `PYRIGHT_THREADS` is set too. Only `make typecheck-pyright` reads it, as with
`PYRIGHT_THREADS`.

A process whose heap nears Node's limit, which defaults to about 4 GB on CI's runners, empties its
whole type cache and re-evaluates what it still needs, which `--verbose` reports as `Emptying type
cache`. It can do that in the middle of a file, and then reports a used `import a.b` as unused or a
type as unknown ([#15632](https://github.com/pydantic/pydantic-ai/issues/15632)). CI raises the limit
with `NODE_OPTIONS`: 6 GB for each of a pull request's three workers, and 12 GB for each of the two
parts on merge groups and pushes. On CI's runners, one process over the whole project with a 12 GB
limit still emptied its cache 46 to 51 times, two workers with 6 GB each did 11 to 44 times, and
neither of the two parts ever did: the larger one peaked at 8.4 GB.

## Documentation Changes

[`docs/navigation.yml`](https://github.com/pydantic/pydantic-ai/blob/main/docs/navigation.yml)
owns the sidebar, public routes, and redirects for
[Pydantic AI's documentation](https://pydantic.dev/docs/ai/). Update it when adding, removing,
or moving a page. `tests/test_docs_navigation.py` fails when a page under `docs/` has no entry; a
page that stays unpublished on purpose goes in its `UNPUBLISHED_PAGES`, with the reason.

All routes in `docs/navigation.yml` are relative to the Pydantic AI documentation root. Give each
page its complete canonical route in `slug`; use `aliases` only for redirect sources. Do not prefix
either value with `/ai` or a leading slash.

When you need to check navigation, visuals, links, or other rendered behavior, ask a maintainer to add
the `trigger:docs-preview` label to the pull request. This checks the navigation manifest, referenced
Markdown files, routes, aliases, and redirects in `pydantic/unified-docs`. Same-repository PRs also get
a rendered preview; fork PRs receive navigation validation only. `pydantic-docs[bot]` posts separate
navigation and preview results on the PR. Check that the reported SHA matches the head you want to
inspect, and use the preview's **this commit** link for that source head. The stable **latest** link
points to the latest deployed preview; re-add the label after source changes to request a new preview.

CI checks that every link between doc pages resolves, anchor included, and fails on `Cannot find
fragment`. A heading's anchor is generated from its text, so renaming one silently breaks every link
pointing at it. Where a heading is linked to, pin its anchor with `{#custom-id}` — the heading text
is then free to change without moving the anchor.

## Rules for adding new models to Pydantic AI {#new-model-rules}

To avoid an excessive workload for the maintainers of Pydantic AI, we can't accept all model contributions, so we're setting the following rules for when we'll accept new models and when we won't. This should hopefully reduce the chances of disappointment and wasted work.

- To add a new model with an extra dependency, that dependency needs > 500k monthly downloads from PyPI consistently over 3 months or more
- To add a new model which uses another model's logic internally and has no extra dependencies, that model's GitHub org needs > 20k stars in total
- For any other model that's just a custom URL and API key, we're happy to add a one-paragraph description with a link and instructions on the URL to use
- For any other model that requires more logic, we recommend you release your own Python package `pydantic-ai-xxx`, which depends on [`pydantic-ai-slim`](install.md#slim-install) and implements a model that inherits from our [`Model`][pydantic_ai.models.Model] ABC

If you're unsure about adding a model, please [create an issue](https://github.com/pydantic/pydantic-ai/issues).

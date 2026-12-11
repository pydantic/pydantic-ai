# Upgrade notes

Map what changes between the oldest written-against version (see [Date the code](#date-the-code); the installed version when the code has kept up) and the target version (the latest, unless the user names one) to the code you inventoried. The source is the [upgrade guide](https://pydantic.dev/docs/ai/project/changelog/), which is published for the latest release. When the target is an older release, read that release's copy, `https://raw.githubusercontent.com/pydantic/pydantic-ai/v<target>/docs/changelog.md`, or use the published guide and ignore releases newer than the target.

## Installed on V1 (1.x)

Moving to V2 is a migration, not a catch-up. Follow the guide's recommended path in its [v2.0.0b1 entry](https://pydantic.dev/docs/ai/project/changelog/#v200b1-2026-05-20):

1. Upgrade to the latest V1 release and resolve every deprecation warning. The warnings name the new API, so the test suite run with warnings visible finds most of the work.
2. Upgrade to V2 and make the [changes not covered by deprecation warnings](https://pydantic.dev/docs/ai/project/changelog/#changes-not-covered-by-deprecation-warnings).

Report the changes from that list whose APIs the repository uses, then continue below from v2.0.0. The release-notes pass below covers the remaining 1.x releases too.

## Installed on V2

1. Read [Catching up across V2 minor releases](https://pydantic.dev/docs/ai/project/changelog/#catching-up-across-v2-minor-releases). It lists, newest first, every compatibility note since v2.0.0, under the release that shipped it, with a link to its pull request. Take the notes from releases newer than the oldest written-against version (see [Date the code](#date-the-code)), up to the target.
2. Releases v2.1.0 through v2.32.2 predate the compatibility-notes section: when the oldest written-against version is older than v2.33.0, also read those releases' notes on [GitHub Releases](https://github.com/pydantic/pydantic-ai/releases).
3. Read [Breaking Changes](https://pydantic.dev/docs/ai/project/changelog/#breaking-changes) for the releases in the same range: a few changes, such as the v2.60.0 message-history change, are explained there in more depth.
4. Read [Deprecations](https://pydantic.dev/docs/ai/project/changelog/#deprecations). Deprecated APIs keep working until V3 and warn with `PydanticAIDeprecationWarning`, which names the replacement; report each one the repository uses.

## Date the code

The installed version says what the code runs on, not what it was written against: code written for an older release keeps that release's assumptions after the dependency is bumped, and can already be broken at the installed version. Estimate when each agent's code was written:

1. List the agents: each place an `Agent` is built (directly or through the repository's own factory; agents built by one shared factory count as one), with the code it runs through: its tools, the model setup, wrappers and fallback code it uses, history handling, and the function that runs it. For each, record the Pydantic AI APIs it uses, directly or through the repository's wrappers: model classes and settings, capabilities, toolsets, output types, message types, run methods, and durable or UI integrations. Run `git blame --no-textconv` on the lines of that code that use Pydantic AI and take their author dates (`--no-textconv` keeps a `.gitattributes` diff driver in the checkout from running on its files). When the repository builds a single `Agent`, split its code into parts by subsystem and date each part. In a shallow clone, deepen it first (`git fetch --shallow-since=<date>` or `--unshallow`), from a remote you've checked points at the repository under review (`git remote -v`); when that fails, GitHub's GraphQL `blame` field on a file at a commit gives the same dates without a clone, but use it only for a commit the remote already has (`git branch -r --contains <commit>`), so no local-only path or revision is sent to GitHub. Pass the path and revision as literal strings in a fixed query (`gh api graphql -f query=... -f path=<path> -f rev=<sha>`; never `-F`/`--field`, which reads a local file when a value starts with `@`). When the history starts with one imported or squashed commit, date from the oldest lockfile instead. If no history is available, say so under blind spots and fall back to the oldest version the dependency constraints allow.
2. Map each line to the version the repository had installed when it was written: read the lockfile nearest to the code (the package's own, in a multi-package repository) at that commit, for example `git show <commit>:<path>/uv.lock | grep -A1 'name = "pydantic-ai-slim"'`, and take its `pydantic-ai-slim` version. Print only the lines that name the Pydantic AI packages and their versions, never the whole file: old lockfiles can hold dependency URLs with credentials that are gone from the checkout. When the lockfiles disagree, use the one the code's package installs from and say so. Only without a lockfile, take the latest release of the installed major version published before the date (the `upload_time` of each version in `https://pypi.org/pypi/pydantic-ai-slim/json`), leaving out other majors: maintenance releases of an older major keep coming out after a newer one.
3. Group the dates by agent (and code no agent owns by package or directory), and take the era that most of the agent's Pydantic AI lines support as its **written-against version**, not a single outlier line (a moved or reformatted file carries a misleading date). A component much older than the code around it, such as a shared adapter, is dated and walked on its own. Code a migration across a major version re-touched dates to that migration's release. When the code uses an API newer than the date suggests (an override of a hook that first shipped later), the written-against version is at least the release that first has it. Confirm with the lockfile's history where you can: `git log --no-textconv -G 'pydantic-ai-slim' --format='%h %ad' -- <lockfile>` lists the commits that changed it, and the filtered `git show` above reads the version at each.
4. Agents with the same written-against version and similar APIs share the walk below, so release notes are read once per version range, not once per agent.

## Walk each agent's changelog

Code is written against the release it was written for, and what changed after that is what it misses. For each agent, read the release notes from its written-against version up to the target (fetched once, as in [Read the release notes](#read-the-release-notes-for-what-the-code-could-use)), and keep the compatibility notes, features and bug fixes that name an API the agent uses or that fix a symptom its code works around; a pull request's `Replaces:` line names the workaround it replaces. When a walk spans many releases, first keep the lines that name the agent's APIs, then read those in full. Confirm each one at the call site, then sort it:

- **The API changed:** something the agent uses was deprecated or behaves differently from what its code assumes. Report it under the release that changed it, saying "already broken at the installed version" when it is.
- **A built-in replaces its code:** a feature that does what the agent does by hand, such as per-request model fallback where the code restarts the whole run on another model. It is available now if it shipped by the installed version, otherwise after upgrading.
- **A fix it doesn't have yet:** a bug fix after the installed version for a symptom the agent hits or works around.
- **A workaround it no longer needs:** a bug fix between the written-against and the installed version for something the agent's code works around. Say what to remove, and check that the fix covers the agent's case.

Attach to each agent the repository's own issues and pull requests that concern its code (from the [learn pass](../SKILL.md#learn-pass-what-the-repository-had-to-build)), so a problem already reported shows up next to the change that addresses it.

## Map each note to the code

Cover the notes from the oldest written-against version (see [Date the code](#date-the-code)) up to the target, not only from the installed version: code written against an older API can already be broken at the installed version.

For each note, search the repository for the APIs, settings, message parts, or provider it names (in its code, and in its docs, notebooks and docstring examples, which you report as docs), and confirm at the call site that the code relies on the old behavior:

- **Affects this code:** the note, its release and pull request, the `file:line` it touches, and what to change.
- **Doesn't apply:** group these in one line with the reason (provider not used, API not imported), so the user can see they were checked.
- **Can't tell:** behavior that depends on data or configuration outside the repository, such as stored message histories, durable workflows paused across the upgrade, or a provider's account settings. Put these under blind spots.

Some changes break code silently: an `isinstance` check that stops matching, a `getattr(..., None)` on a removed field, an exact-type check on an error that is now a subclass, a compared literal such as a `part_kind`. Work those from the code side: for each hit of the "Inspecting framework types and values" shape in [Re-implementation shapes](SHAPES.md), tests included, look the name up in the upgrade guide, and report a confirmed change under the release that made it, saying "already broken at the installed version" when it is.

Changes that affect stored data come first: message histories saved before the upgrade, and durable workflows that are mid-run when the new version deploys. Say whether the repository stores either.

A change that already applies at the installed version (an API removed or deprecated in a release the repository is already on) goes in this section too, under the release that made it, with what to change.

## Private members

Release notes describe public API only, so they never mention a private method that was removed or changed. For each private attribute or method the repository uses or overrides on a framework class (found by the "reaching into internals" shape), check that it still exists with the same signature at the target version, for example by reading the class at `https://github.com/pydantic/pydantic-ai/tree/v<version>` or by importing it in an isolated environment with `python -P`. When it changed, find the first release where it did by checking releases in between, and report it under that release as a compatibility change, with the public API that replaces it.

Also search for code that checks the Pydantic AI version before patching (`__version__`, `importlib.metadata.version`, `startswith('2.57.')`): a bump silently turns the patch off, so check whether the bug it patches is still in the target and report it as an upgrade blocker when it is. To check that a private member exists, installing `pydantic-ai-slim` alone is enough; to check behavior, install the locked versions of its dependencies too, from PyPI. Never install the repository's own lockfile or its git or local-path dependencies, whose build hooks would run with your permissions.

For each subclass of a framework class, also check the other direction: every attribute and method the subclass defines (private ones included) against the names the framework class has at the target version. A name the framework added later, such as a new dataclass field or method, silently replaces or is replaced by the subclass's own; comparing signatures doesn't catch it, so list the class's members at both versions (for example `dir()` or `dataclasses.fields()` with `python -P` in an isolated environment) and report each new collision.

## Read the release notes for what the code could use

Each release's notes on [GitHub Releases](https://github.com/pydantic/pydantic-ai/releases) list its changes, one line per pull request, under **Compatibility Notes**, **Features** and **Bug Fixes**. Fetch the releases between the oldest written-against version (see [Date the code](#date-the-code)) and the target, for example from `https://api.github.com/repos/pydantic/pydantic-ai/releases?per_page=100` (paged; newest first). Pydantic AI Harness releases from before it joined that repository, up to 0.36.0, are on [its own releases page](https://github.com/pydantic/pydantic-ai-harness/releases).

1. **Compatibility Notes:** check every one, as above.
2. **Features and Bug Fixes:** a jump across many releases holds hundreds of lines, most about providers, integrations or packages the repository doesn't use. Keep only the lines that name something on the surface from the inventory (a provider it calls, a module it imports, an integration it has) or that fix a symptom its code works around. Then search the code for what each kept line would replace or change, and confirm at the call site. Each line links its pull request: when the pull request's description has a line starting `Replaces:` outside an HTML comment, it names the hand-written workaround the change replaces, so search the code for that. Ignore `Replaces:` lines inside `<!-- -->` comments, which are template placeholders.
3. Report each finding under "After upgrading to X", grouped by the release that brings it. A bug fix that removes a failure the code hits today is a correctness finding and ranks first. Decide whether it hits today from the repository's locked versions (of Pydantic AI and of the provider SDK the fix is about), not from whether it could: say "fails today with the locked `<sdk>` <version>", or say why it doesn't.

## Find the release that first has an API

For an adoption finding whose replacement the repository can't import yet, the release that brings it is the earliest release whose notes name it. Search the release notes, newest first, for the API's name, and take the oldest match; then confirm it on that release's docs or source at `https://github.com/pydantic/pydantic-ai/tree/v<version>`. A note can name an API after it shipped, for example when it deprecates the old one in its favor: if the API is already in the source of the release before the match, check earlier releases until you find the first that has it. If no note names it, say "in the latest release" rather than guessing an older one. A note that mentions an API, the upgrade guide included, doesn't show that it shipped in that release: check the source at the tag, and a replacement listed under "Available now" must exist at the installed version.

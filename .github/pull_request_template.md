- Closes #<issue>

<!-- Thank you for contributing to Pydantic AI! -->

<!-- Please read the contributing guide: https://pydantic.dev/docs/ai/project/contributing/ -->

<!-- For non-trivial changes, link an issue that a maintainer has agreed on -->
<!-- and assigned to you. Unassigned PRs may be auto-closed. -->
<!-- Trivial fixes (typos, broken links, small doc improvements) don't need an issue. -->

<!-- For a version-policy-permitted compatibility impact, add the `compatibility impact` label -->
<!-- and place this warning immediately after the PR's opening explanation: -->
<!-- > [!WARNING] -->
<!-- > **Compatibility impact:** Existing code that ... may ... -->
<!-- > -->
<!-- > **Why this can ship in a minor release:** ... -->
<!-- > -->
<!-- > **Migration:** ... -->

<!-- Does this replace something users often build by hand, such as a retry loop, a model fallback or history trimming? -->
<!-- If so, write a line like this one below this comment, outside it, so coding agents that advise on adopting and upgrading can find it: -->
<!-- Replaces: <the workaround, for example hand-written retry loops around `agent.run`> -->

<!-- Changing something you can see in Pax (the terminal or web UI, or a plugin's UI)? Include a screenshot; see src/pydantic_ai_pax/scripts/screenshots/README.md. -->

<!-- Adding a capability? Most capabilities belong in Pydantic AI Harness, not here. -->
<!-- See: https://pydantic.dev/docs/ai/harness/#when-do-you-need-the-harness -->

### Checklist

- [ ] No **breaking changes** in accordance with the [version policy](https://github.com/pydantic/pydantic-ai/blob/main/docs/version-policy.md).
- [ ] Any permitted **compatibility impact** has a label, warning, migration and release note, and an exact API-check waiver if the gate reports it.
- [ ] **PR title** is fit for the [release changelog](https://github.com/pydantic/pydantic-ai/releases).

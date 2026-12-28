# Scope Playwright CDP interception to owned targets

[#16734](https://github.com/pydantic/pydantic-ai/issues/16734) asks for interception scoped before Chromium emits a paused request. Today `PlaywrightBrowserSession` enables `Fetch` at the browser target and checks ownership when the event arrives. The implementation should scope traffic at the source and preserve the existing `EgressPolicy` checks.

## Chromium results

Local loopback checks used Playwright 1.65.2 and Chromium 159.0.8154.6. Requests completed normally in the browser.

| Approach | Result |
| --- | --- |
| Playwright CDP session on an owned page | Observed both hops of a redirect triggered by an already-loaded default-context page. The context route continued to run. The same request in a second context produced no event on the owned session. |
| Playwright CDP session on an owned cross-site frame | Observed a fetch after the frame attached. Attachment during the first frame navigation remains to be verified. |
| Flattened CDP on an owned page | Matched the Playwright page result, and saw a dedicated worker's fetch through the page session. |
| Flattened CDP on the worker itself | Chromium attached the worker but reported `Fetch.enable` as unavailable there. |
| Flattened `Target.autoAttachRelated` on an opener | The popup loaded normally. This setup did not observe its initial navigation. |
| Browser-target `Fetch` enabled after a service worker or shared worker was running | Both workers completed an ordinary redirect. The browser-target session received no paused event in these cases. This fixture used a stand-alone CDP session and a page with the browser's native worker APIs. |

The existing Chromium checks for context isolation during startup and policy checks on the session's first page passed. See the [Playwright session API](https://playwright.dev/python/docs/api/class-browsercontext#browser-context-new-cdp-session), [Playwright service-worker routing](https://playwright.dev/python/docs/service-workers#network-events-and-routing), [CDP Fetch](https://chromedevtools.github.io/devtools-protocol/tot/Fetch/) and [CDP Target](https://chromedevtools.github.io/devtools-protocol/tot/Target/).

## Proposed design

1. Reuse the `BrowserContext.new_cdp_session` already opened by `_track_frames` for pages the session creates or adopts. Install the existing request and document-response policies before handing tool-created pages to tools. For an owned out-of-process frame, evaluate enabling `Fetch` on the child session before `Runtime.runIfWaitingForDebugger`. With the existing child transport, the pause events and replies would use the same nested CDP messaging. Verify the frame's first navigation and worker HTTP, including nested workers, on already-loaded and fresh documents.
2. Keep the existing child-target messaging to install the worker script and record frame IDs before resuming child targets. If needed for scoped startup or child setup, evaluate flattened CDP with recursive auto-attachment, worker script installation, and frame discovery before resuming each child. Playwright's public session API addresses a page or frame directly. A second transport would have to support the existing authenticated remote CDP endpoints, share the session's timeout and teardown, and reuse the repo's CDP message handling where practical. The deprecation item in #16734 stays open until that child-target replacement is verified.
3. Before replacing browser-target interception, compare current and proposed policy behavior through the first navigation of an owned popup or frame and across worker redirects. For service and shared workers already present in an inherited context, evaluate `Target.attachToTarget` on a worker target whose browser context and client ownership are known, then check whether Chromium supports `Fetch` on that session. Test the actual `PlaywrightBrowserSession` with its service-worker route and page scripts, including both service-worker routing settings. Retain the current implementation until scoped interception can preserve existing coverage. Bring any confirmed coverage limits or behavior changes to the maintainer for a decision on the implementation and documentation.
4. Keep target registration, pending replies, and detach tied to the session. Test closing a target during setup and ending a session with requests in flight. Teardown must leave the attached browser usable and release interception on inherited pages.

## Acceptance checks

- Exercise both `cdp_context` modes in the existing Chromium tests. A successful request in an unrelated context should produce zero `Fetch.requestPaused` events on the interception connection, including while the session starts and when both contexts use the same URL.
- Check normal navigation, redirects, document responses, popup startup, out-of-process frames, and dedicated and nested workers. Re-run the existing allowlist, blocklist, request classification, and default-context redaction checks. Test future traffic from an inherited document separately from traffic already in flight at attach time.
- Check service-worker redirects with `PLAYWRIGHT_DISABLE_SERVICE_WORKER_NETWORK` unset and set. For shared workers, distinguish an existing worker from a worker created by a document loaded after the page guard was installed. Use ordinary loopback traffic to verify which requests the current route or interception handles before choosing the replacement's target sessions.
- Keep the launched-browser proxy and its tests from [#16849](https://github.com/pydantic/pydantic-ai/pull/16849) and [#17612](https://github.com/pydantic/pydantic-ai/pull/17612). The current [#16409](https://github.com/pydantic/pydantic-ai/pull/16409/files) diff rejects Playwright use in an `Egress` run at the capability and toolset entry points. Keep those entry points compatible. The attached browser retains its own network configuration.
- Update the Playwright docs and threat model to describe the verified coverage and limits. Update the harness skill if usage changes, and record the scoped CDP interface and lifecycle decisions in branch context.

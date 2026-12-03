# Pydantic AI Browser Control

A Chrome extension that lets [Pydantic AI](https://pydantic.dev/docs/ai/) agents work in tabs of the browser you
use every day, signed in as you. Agents speak the Chrome DevTools Protocol (CDP) to it as they would to Chrome's
debugging port, but it needs no setting at `chrome://inspect`, and no approval for each connection.

It works in Chrome, Chromium, Edge, Brave, Arc and Vivaldi (version 125 or later) on macOS, Linux and Windows.

## Using it

1. Install the extension from the Chrome Web Store.
2. Register its relay, the program the extension talks to, once:

   ```bash
   python -m pydantic_ai_harness.cdp_browser install-relay
   ```

3. Give an agent the [`CDPBrowser`](https://pydantic.dev/docs/ai/harness/cdp-browser/) capability with
   `extension=True`:

   ```python
   from pydantic_ai import Agent
   from pydantic_ai_harness import CDPBrowser

   agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[CDPBrowser(extension=True)])
   ```

Either of the first two steps can come first: the extension retries starting the relay, backing off to every 30
seconds. Click the extension's toolbar button to see whether it is connected, and how many agents are using it.
While it is not connected, the window shows the command that registers the relay with this browser, and a
"Check for relay" button that looks for it at once.

Each run opens a tab of its own and closes it when the run ends. While a tab is attached, the browser shows
"Pydantic AI Browser Control started debugging this browser"; pressing Cancel there detaches it, and the agent's
commands then fail.

Giving an agent your browser lets it act as you, with every sign-in of the browser, and `CDPBrowser`'s egress
policy cannot contain it here: see
[Your own browser, through the extension](https://pydantic.dev/docs/ai/harness/cdp-browser/#your-own-browser-through-the-extension).
If you need to give an agent safe access to a browser, use a standalone Chrome, which `CDPBrowser` launches by
default, or better, a hosted one such as
[Browser Use Cloud](https://pydantic.dev/docs/ai/harness/cdp-browser/#browser-use-cloud).

## How it works

```text
agent --CDP over WebSocket--> relay --native messaging (stdio)--> extension --chrome.debugger--> tab
```

- An extension can only start a program that a manifest outside the browser names, and installing an extension
  cannot write one. `install-relay` writes it, and the manifest allows only this extension's id.
- The relay is the extension's native messaging host. The browser starts it when the extension connects, and it
  serves CDP on a random `127.0.0.1` port behind a random token. Its source is
  [`_cdp_relay.py`](../src/pydantic_ai_harness/pydantic_ai_harness/cdp_browser/_cdp_relay.py) in
  `pydantic-ai-harness`.
- `service-worker.js` passes each agent's commands to its tab with `chrome.debugger`, and the tab's events back.
  Extensions cannot use most `Target.*` commands, so the ones agents send to the browser (`createTarget`,
  `attachToTarget`, `setAutoAttach`, `getTargets`, `getTargetInfo`, `setDiscoverTargets`, `activateTarget`,
  `closeTarget`) are emulated with `chrome.tabs`. Other browser-level commands return an error.

## Permissions

| Permission | Used for |
|---|---|
| `debugger` | Sending CDP commands to the tabs agents open, and receiving their events |
| `tabs` | Opening, listing, focusing and closing tabs, and reading their URLs and titles |
| `nativeMessaging` | Starting the relay and exchanging messages with it |
| `alarms` | Reconnecting to the relay if the browser stopped the service worker |

## Limits

- A command larger than 1 MB, such as a `Runtime.evaluate` with a very long expression, fails: native messaging
  caps what the browser accepts. Results and events can be up to 64 MiB.
- `chrome://` pages, other extensions' pages and the Chrome Web Store cannot be attached to.
- Snap and Flatpak browsers on Linux cannot start the relay, as their sandbox does not allow it.
- A tab that an agent's tab opens is attached once it exists, so its first request is made before any client can
  intercept it.

## Developing

Load this directory unpacked: open `chrome://extensions`, turn on Developer mode, click "Load unpacked" and choose
`browser-extension`. The `key` in `manifest.json` fixes the extension's id, so an unpacked copy has the id the
relay's manifest allows, `EXTENSION_ID` in
[`_extension.py`](../src/pydantic_ai_harness/pydantic_ai_harness/cdp_browser/_extension.py). A test fails if the
two differ.

There is no JavaScript test suite. After changing the extension or the relay, run the smoke script, which loads
this directory into Chrome for Testing and checks it through real agent runs:

```bash
npx @puppeteer/browsers install chrome@stable --path /tmp/cft
CHROME_FOR_TESTING='/tmp/cft/chrome/.../Google Chrome for Testing' \
    uv run python src/pydantic_ai_harness/scripts/cdp_browser_extension_smoke.py
```

## Publishing

Bump `version` in `manifest.json`, zip the contents of this directory without this README, and upload the zip in
the Chrome Web Store developer dashboard. On the first upload the store assigns the extension's id: copy the
store's public key into `key` in `manifest.json` and the new id into `EXTENSION_ID`, so unpacked copies and the
relay's manifest keep matching the published extension.

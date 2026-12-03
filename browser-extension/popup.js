// The window shown when the toolbar button is clicked: whether the relay is connected, the command that registers
// it when it isn't, and a link to the docs.
// The service worker answers {type: 'status'} with the state; this asks each second while the window is open.

const DOCS = 'https://pydantic.dev/docs/ai/harness/cdp-browser/';

const STATES = {
  connected: 'Connected to the relay',
  connecting: 'Connecting to the relay…',
  disconnected: 'Not connected to the relay',
};

const INSTALL = 'pydantic_ai_harness.cdp_browser install-relay';

// Chrome's message when no manifest registers the relay
const unregistered = ({state, lastError}) => state !== 'connected' && Boolean(lastError?.includes('not found'));

function describe(status) {
  const {state, clients, lastError} = status;
  if (state === 'connected') {
    return clients ? `${clients} agent${clients > 1 ? 's' : ''} connected.` : 'Ready: no agents connected.';
  }
  if (unregistered(status)) return 'The relay isn\'t registered with this browser. Register it with:';
  return lastError ? `${lastError}. Retrying…` : '';
}

// The name `install-relay --browser` takes for this browser, or undefined when it can't be told. Browsers built
// on Chrome that report its brand (Arc, and Chrome's Beta and Canary channels) are taken for Chrome, and Chrome
// for Testing for Chromium.
async function browserName() {
  if (navigator.brave) return 'brave';
  const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
  if (tab && 'vivExtData' in tab) return 'vivaldi';
  const brands = (navigator.userAgentData?.brands ?? []).map(({brand}) => brand);
  if (brands.includes('Microsoft Edge')) return 'edge';
  if (brands.includes('Google Chrome')) return 'chrome';
  if (brands.includes('Chromium')) return 'chromium';
}

async function showCommand() {
  const browser = await browserName();
  const command = INSTALL + (browser ? ` --browser ${browser}` : '');
  document.getElementById('uv').textContent = `uv run -m ${command}`;
  document.getElementById('python').textContent = `python -m ${command}`;
  for (const copy of document.querySelectorAll('button[data-copy]')) {
    copy.addEventListener('click', async () => {
      await navigator.clipboard.writeText(document.getElementById(copy.dataset.copy).textContent);
      copy.textContent = 'Copied';
      setTimeout(() => (copy.textContent = 'Copy'), 1500);
    });
  }
}

// Shows the status. `type` is 'status', or 'connect' to have the service worker look for the relay first.
async function refresh(type = 'status') {
  let status;
  try {
    status = await chrome.runtime.sendMessage({type});
  } catch {
    status = {state: 'connecting', clients: 0, lastError: null};
  }
  document.getElementById('status').className = `status ${status.state}`;
  document.getElementById('state').textContent = STATES[status.state];
  document.getElementById('detail').textContent = describe(status);
  document.getElementById('commands').hidden = !unregistered(status);
  document.getElementById('check').hidden = status.state !== 'disconnected';
}

document.getElementById('version').textContent = `v${chrome.runtime.getManifest().version}`;
document.getElementById('docs').href = DOCS;
showCommand();
document.getElementById('check').addEventListener('click', () => refresh('connect'));
refresh();
setInterval(refresh, 1000);

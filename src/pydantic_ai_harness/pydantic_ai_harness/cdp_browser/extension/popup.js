// The window shown when the toolbar button is clicked: whether the relay is connected, and a link to the docs.
// The service worker answers {type: 'status'} with the state; this asks each second while the window is open.

const DOCS = 'https://pydantic.dev/docs/ai/harness/cdp-browser/';

const STATES = {
  connected: 'Connected to the relay',
  connecting: 'Connecting to the relay…',
  disconnected: 'Not connected to the relay',
};

function describe({state, clients, lastError}) {
  if (state === 'connected') {
    return clients ? `${clients} agent${clients > 1 ? 's' : ''} connected.` : 'Ready: no agents connected.';
  }
  if (lastError?.includes('not found')) {
    // Chrome's message when no manifest registers the relay
    return 'The relay isn\'t registered with this browser. Register it with: ' +
      'python -m pydantic_ai_harness.cdp_browser install-extension';
  }
  return lastError ? `${lastError}. Retrying…` : '';
}

async function refresh() {
  let status;
  try {
    status = await chrome.runtime.sendMessage({type: 'status'});
  } catch {
    status = {state: 'connecting', clients: 0, lastError: null};
  }
  document.getElementById('status').className = `status ${status.state}`;
  document.getElementById('state').textContent = STATES[status.state];
  document.getElementById('detail').textContent = describe(status);
}

document.getElementById('version').textContent = `v${chrome.runtime.getManifest().version}`;
document.getElementById('docs').href = DOCS;
refresh();
setInterval(refresh, 1000);

// Relays Chrome DevTools Protocol messages between the browser's tabs and the CDP relay (`cdp_relay.py`, the
// native messaging host).
//
// Chrome starts the relay when this worker calls `connectNative`, if it has been registered, which
// `python -m pydantic_ai_harness.cdp_browser install-relay` does.
// The relay accepts CDP WebSocket connections from clients (agents) and forwards each client's messages here as
// `{type: 'cdp', client, message}`. Commands sent to a session go to its tab through `chrome.debugger`. Extensions
// can't use most `Target.*` commands, so the ones clients send to the browser are emulated with `chrome.tabs`. A
// tab's target id is the one Chrome gives its page, which is also its main frame's id: clients compare the two to
// tell a top-level navigation from a frame's. Its session id is `session-<tabId>`.
//
// A client that turns on `Target.setAutoAttach` on a tab's session gets the tab's frames and workers as sessions of
// their own, with the ids Chrome gives them. A client that turns it on for the browser is attached to each tab that
// one of its tabs opens. Chrome can't hold such a tab until the client is ready, as it does over its own debugging
// port, so the tab can make requests before the client has attached to it.

const HOST = 'dev.pydantic.browser_cdp';
const PROTOCOL_VERSION = '1.3';
// Seconds between attempts to start the relay, doubling up to the maximum while it fails
const RETRY_FIRST = 1;
const RETRY_MAX = 30;

let port = null;
// whether the relay has answered hello, and why the last connection failed; the popup shows both
let relayReady = false;
let lastError = null;
let retry = RETRY_FIRST;
let retryTimer = null;
// client id: {discover: bool, autoAttach: bool, tabs: Set<tabId>, opened: Set<tabId>}, where `opened` are the tabs
// its tabs opened
const clients = new Map();
// tabId: Set<client id> of the clients attached to it
const attached = new Map();
// tabId: the promise of the debugger attaching to it, while it does
const attaching = new Map();
// session id of a frame or worker Chrome attached to: the tabId it belongs to
const children = new Map();

// tabId: the target id last seen for it, for when the tab has gone and Chrome no longer lists it
const targetIds = new Map();

const sessionId = (tabId) => `session-${tabId}`;
const tabOfSession = (id) => {
  const match = typeof id === 'string' && id.startsWith('session-') ? Number(id.slice('session-'.length)) : NaN;
  if (!Number.isInteger(match)) throw new Error(`no such session: ${id}`);
  return match;
};

// Chrome's id for the tab's page target, among the targets `chrome.debugger.getTargets()` returned.
function targetIdOf(tabId, targets) {
  const target = targets.find((t) => t.tabId === tabId);
  if (!target) throw new Error(`no such tab: ${tabId}`);
  targetIds.set(tabId, target.id);
  return target.id;
}

async function tabOfTarget(id) {
  const target = (await chrome.debugger.getTargets()).find((t) => t.id === id);
  if (target?.tabId === undefined) throw new Error(`no such target: ${id}`);
  return target.tabId;
}

function connect() {
  clearTimeout(retryTimer);
  if (port) return;
  try {
    port = chrome.runtime.connectNative(HOST);
  } catch (e) {
    return scheduleRetry(String(e));
  }
  port.onMessage.addListener(onHostMessage);
  port.onDisconnect.addListener(() => {
    // the message says why: not installed ("Specified native messaging host not found."), or it exited
    const why = chrome.runtime.lastError?.message;
    port = null;
    relayReady = false;
    for (const client of [...clients.keys()]) closeClient(client);
    scheduleRetry(why);
  });
  port.postMessage({type: 'hello', version: chrome.runtime.getManifest().version});
}

function scheduleRetry(why) {
  lastError = why ?? 'relay exited';
  setStatus(`not connected (${why ?? 'relay exited'})`);
  retryTimer = setTimeout(connect, retry * 1000);
  retry = Math.min(retry * 2, RETRY_MAX);
}

function setStatus(text, badge = '') {
  chrome.action.setTitle({title: `Pydantic AI Browser Control: ${text}`});
  chrome.action.setBadgeText({text: badge});
}

function showClients() {
  const n = clients.size;
  setStatus(n ? `${n} client${n > 1 ? 's' : ''} connected` : 'ready', n ? String(n) : '');
}

function send(client, message) {
  port?.postMessage({type: 'cdp', client, message});
}

async function onHostMessage(message) {
  switch (message.type) {
    case 'welcome':
      retry = RETRY_FIRST;
      relayReady = true;
      lastError = null;
      showClients();
      break;
    case 'open':
      clients.set(message.client, {discover: false, autoAttach: false, tabs: new Set(), opened: new Set()});
      showClients();
      break;
    case 'close':
      closeClient(message.client);
      break;
    case 'cdp':
      await onCommand(message.client, message.message);
      break;
  }
}

async function onCommand(client, {id, method, params = {}, sessionId: session}) {
  try {
    const result = session
      ? await sessionCommand(client, session, method, params)
      : await browserCommand(client, method, params);
    send(client, {id, result: result ?? {}, ...(session && {sessionId: session})});
  } catch (e) {
    send(client, {id, error: {code: -32000, message: e.message ?? String(e)}, ...(session && {sessionId: session})});
  }
}

async function sessionCommand(client, session, method, params) {
  const child = children.get(session);
  const tabId = child ?? tabOfSession(session);
  if (!attached.get(tabId)?.has(client)) throw new Error(`no such session: ${session}`);
  if (child !== undefined) return chrome.debugger.sendCommand({tabId, sessionId: session}, method, params);
  if (method === 'Target.getTargetInfo') return {targetInfo: await targetInfo(await chrome.tabs.get(tabId))};
  return chrome.debugger.sendCommand({tabId}, method, params);
}

async function browserCommand(client, method, params) {
  switch (method) {
    case 'Target.getTargets':
      return {targetInfos: await targetInfos((await chrome.tabs.query({})).filter(debuggable))};
    case 'Target.getTargetInfo':
      return {targetInfo: await targetInfo(await chrome.tabs.get(await tabOfTarget(params.targetId)))};
    case 'Target.setDiscoverTargets':
      clients.get(client).discover = Boolean(params.discover);
      return {};
    case 'Target.createTarget': {
      const tab = await chrome.tabs.create({url: params.url || 'about:blank', active: !params.background});
      return {targetId: targetIdOf(tab.id, await chrome.debugger.getTargets())};
    }
    case 'Target.setAutoAttach':
      clients.get(client).autoAttach = Boolean(params.autoAttach);
      return {};
    case 'Target.attachToTarget':
      return {sessionId: await attach(client, await tabOfTarget(params.targetId))};
    case 'Target.detachFromTarget':
      await release(client, tabOfSession(params.sessionId));
      return {};
    case 'Target.activateTarget': {
      const tab = await chrome.tabs.update(await tabOfTarget(params.targetId), {active: true});
      await chrome.windows.update(tab.windowId, {focused: true});
      return {};
    }
    case 'Target.closeTarget':
      await chrome.tabs.remove(await tabOfTarget(params.targetId));
      return {success: true};
    case 'Browser.getVersion':
      return {
        protocolVersion: PROTOCOL_VERSION,
        product: 'Chrome (via the Pydantic AI Browser Control extension)',
        userAgent: navigator.userAgent,
      };
    default:
      throw new Error(`${method} isn't available through the Pydantic AI Browser Control extension`);
  }
}

// Attaches the client to a tab, and the debugger if no client was attached to it. Tells the client with
// `Target.attachedToTarget`, as Chrome does, and returns the session id.
async function attach(client, tabId) {
  if (!attached.has(tabId)) {
    // one attempt for clients that ask at the same time, as the debugger refuses a second
    if (!attaching.has(tabId)) {
      // the browser shows "Pydantic AI Browser Control started debugging this browser" while any tab is attached
      const attempt = chrome.debugger
        .attach({tabId}, PROTOCOL_VERSION)
        .then(() => attached.set(tabId, new Set()))
        .finally(() => attaching.delete(tabId));
      attaching.set(tabId, attempt);
    }
    await attaching.get(tabId);
  }
  let info;
  try {
    info = await targetInfo(await chrome.tabs.get(tabId));
    if (!clients.has(client)) throw new Error('the client disconnected');
  } catch (e) {
    // The tab closed or the client disconnected while the debugger was attaching. Once the other clients
    // waiting for it have had their turn, let go of a tab that none of them holds.
    setTimeout(() => releaseUnheld(tabId));
    throw e;
  }
  attached.get(tabId).add(client);
  clients.get(client).tabs.add(tabId);
  const params = {sessionId: sessionId(tabId), targetInfo: info, waitingForDebugger: false};
  send(client, {method: 'Target.attachedToTarget', params});
  return sessionId(tabId);
}

function forgetChildren(tabId) {
  for (const [session, tab] of children) if (tab === tabId) children.delete(session);
}

// Detaches the client from a tab, and the debugger once no client is attached to it.
async function release(client, tabId) {
  clients.get(client)?.tabs.delete(tabId);
  if (attached.get(tabId)?.delete(client)) await releaseUnheld(tabId);
}

async function releaseUnheld(tabId) {
  if (attached.get(tabId)?.size !== 0) return;
  attached.delete(tabId);
  forgetChildren(tabId);
  try {
    await chrome.debugger.detach({tabId});
  } catch {
    // the tab has closed
  }
}

async function closeClient(client) {
  const state = clients.get(client);
  if (!state) return;
  clients.delete(client);
  showClients();
  // Tabs the client's tabs opened are closed before the debugger lets go of them: left open, they would carry on
  // with nothing intercepting their requests.
  await Promise.allSettled([...state.opened].map((tabId) => chrome.tabs.remove(tabId)));
  for (const tabId of state.tabs) release(client, tabId);
}

// chrome:// pages, other extensions' pages and the Web Store can't be debugged
const debuggable = (tab) => !/^(chrome|chrome-extension|edge|devtools):/.test(tab.url || tab.pendingUrl || '');

// A tab as a CDP target. Throws if Chrome doesn't list the tab among `targets`, as when it has just closed.
async function targetInfo(tab, targets) {
  targets ??= await chrome.debugger.getTargets();
  const opener = targets.find((t) => t.tabId === tab.openerTabId)?.id;
  return {
    targetId: targetIdOf(tab.id, targets),
    type: 'page',
    title: tab.title ?? '',
    url: tab.url || tab.pendingUrl || '',
    attached: attached.has(tab.id),
    canAccessOpener: false,
    ...(opener !== undefined && {openerId: opener}),
  };
}

// The tabs Chrome lists as targets, from one reading of its targets.
async function targetInfos(tabs) {
  const targets = await chrome.debugger.getTargets();
  const listed = tabs.filter((tab) => targets.some((t) => t.tabId === tab.id));
  return Promise.all(listed.map((tab) => targetInfo(tab, targets)));
}

// Tells the clients that asked to discover targets about a tab, unless it has gone.
async function tellDiscovering(method, tab) {
  if (![...clients.values()].some((state) => state.discover)) return;
  try {
    toDiscovering(method, {targetInfo: await targetInfo(tab)});
  } catch {
    // the tab closed before Chrome could name its target
  }
}

function toDiscovering(method, params) {
  for (const [client, state] of clients) if (state.discover) send(client, {method, params});
}

chrome.debugger.onEvent.addListener((source, method, params) => {
  const holders = attached.get(source.tabId);
  if (!holders) return;
  if (method === 'Target.attachedToTarget') children.set(params.sessionId, source.tabId);
  if (method === 'Target.detachedFromTarget') children.delete(params.sessionId);
  // an event from a frame or worker carries the session id Chrome gave it
  const session = source.sessionId ?? sessionId(source.tabId);
  for (const client of holders) send(client, {method, params, sessionId: session});
});

chrome.debugger.onDetach.addListener((source, reason) => {
  // the tab closed, or the person pressed Cancel on the "started debugging" bar
  const holders = attached.get(source.tabId);
  if (!holders) return;
  attached.delete(source.tabId);
  forgetChildren(source.tabId);
  const params = {sessionId: sessionId(source.tabId), targetId: targetIds.get(source.tabId), reason};
  if (reason === 'target_closed') targetIds.delete(source.tabId);
  for (const client of holders) {
    clients.get(client)?.tabs.delete(source.tabId);
    send(client, {method: 'Target.detachedFromTarget', params});
  }
});

// popup.js asks for the status each second while it's open, and to look for the relay now when its button is
// clicked, rather than at the next retry, which can be 30 seconds away
chrome.runtime.onMessage.addListener((message, _sender, reply) => {
  if (message?.type === 'connect') {
    retry = RETRY_FIRST;
    connect();
  }
  if (message?.type === 'status' || message?.type === 'connect') {
    reply({state: relayReady ? 'connected' : port ? 'connecting' : 'disconnected', clients: clients.size, lastError});
  }
});

chrome.tabs.onCreated.addListener(async (tab) => {
  await tellDiscovering('Target.targetCreated', tab);
  // a tab opened by an attached tab goes to the clients attached to that one, if they auto-attach
  for (const client of [...(attached.get(tab.openerTabId) ?? [])]) {
    if (!clients.get(client)?.autoAttach) continue;
    try {
      await attach(client, tab.id);
      clients.get(client)?.opened.add(tab.id);
    } catch {
      // a page that can't be debugged, such as the new tab page, or the tab has closed
    }
  }
});
chrome.tabs.onUpdated.addListener((_, change, tab) => {
  if ('url' in change || 'title' in change) tellDiscovering('Target.targetInfoChanged', tab);
});
chrome.tabs.onRemoved.addListener((tabId) => {
  for (const state of clients.values()) state.opened.delete(tabId);
  const targetId = targetIds.get(tabId);
  // while the debugger is attached, its detach event still has the id to send, and forgets it afterwards
  if (!attached.has(tabId)) targetIds.delete(tabId);
  if (targetId !== undefined) toDiscovering('Target.targetDestroyed', {targetId});
});

// An open native port keeps this worker running. The alarm restarts the connection if Chrome stopped the worker
// anyway, e.g. while the relay wasn't installed and the retry timer was lost with the worker.
chrome.alarms.create('keep-connected', {periodInMinutes: 0.5});
chrome.alarms.onAlarm.addListener(() => connect());
chrome.runtime.onStartup.addListener(connect);
chrome.runtime.onInstalled.addListener(connect);
connect();

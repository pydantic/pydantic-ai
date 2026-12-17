---
runtimes:
  python:
    version: "3.12"
pre-agent-steps:
  - name: Preinstall Pydantic AI coder agent
    env:
      GITHUB_TOKEN: ${{ github.token }}
      GITHUB_SERVER_URL: ${{ github.server_url }}
    run: |
      # This step runs on the host runner with the checkout as its working
      # directory, before the AWF sandbox exists. -P keeps that directory off
      # sys.path, so a repo-local pip.py or pydantic_ai_harness/ cannot be
      # imported in place of the installed packages.
      #
      # The runtime installs from `requirements.txt` next to this file, at the
      # versions and hashes it pins. These values name it by its git blob id and
      # its sha256, so the revision of this file a workflow imports fixes the
      # bytes it installs. `src/pydantic_ai_harness/scripts/gh_aw_engine_lock.py`
      # rewrites them with the lock.
      lock_version=0.81.0
      lock_blob=ad25d884270072789a735d1a6177f4161c4f70d1
      lock_sha256=28b82813aaf4d9e3c8f48be90ff9f6a29a2bbd2a2fe717ac25f562133e1a5153
      # Only the lock request reads the token, and only on github.com: on another
      # host, such as GitHub Enterprise Server, `github.token` is that host's.
      lock_token=""
      if [ "${GITHUB_SERVER_URL:-}" = "https://github.com" ]; then
        lock_token="${GITHUB_TOKEN:-}"
      fi
      unset GITHUB_TOKEN
      if [ -z "${GH_AW_ENGINE_VERSION:-}" ] || [ "${GH_AW_ENGINE_VERSION}" = "$lock_version" ]; then
        lock="${RUNNER_TEMP}/pydantic-ai-engine-requirements.txt"
        if [ -n "$lock_token" ]; then
          export GITHUB_TOKEN="$lock_token"
        fi
        python3 -P - "$lock" "$lock_blob" "$lock_sha256" <<'PYTHON'
      import hashlib
      import os
      import sys
      import urllib.error
      import urllib.request

      path, blob, digest = sys.argv[1:]


      class RefuseRedirect(urllib.request.HTTPRedirectHandler):
          def redirect_request(self, *args: object) -> None:
              return None


      request = urllib.request.Request(
          f'https://api.github.com/repos/pydantic/pydantic-ai/git/blobs/{blob}',
          headers={'Accept': 'application/vnd.github.raw+json', 'X-GitHub-Api-Version': '2022-11-28'},
      )
      if token := os.environ.get('GITHUB_TOKEN'):
          # urllib copies ordinary headers onto a redirected request, but not this one.
          request.add_unredirected_header('Authorization', f'Bearer {token}')
      try:
          with urllib.request.build_opener(RefuseRedirect).open(request, timeout=60) as response:
              status = response.status
              body = response.read()
      except urllib.error.HTTPError as error:
          sys.exit(f'Fetching the engine runtime lock {blob} returned HTTP {error.code}.')
      if status != 200:
          sys.exit(f'Fetching the engine runtime lock {blob} returned HTTP {status}.')
      if hashlib.sha256(body).hexdigest() != digest:
          sys.exit(f'The engine runtime lock {blob} does not have sha256 {digest}.')
      with open(path, 'wb') as file:
          file.write(body)
      PYTHON
        unset GITHUB_TOKEN lock_token
        python3 -P -m pip install --quiet --user --disable-pip-version-check --require-hashes --no-deps --only-binary :all: -r "$lock"
      else
        # A workflow's own `engine: version:` takes precedence over this file's.
        unset lock_token
        echo "::warning::engine.version ${GH_AW_ENGINE_VERSION} is not ${lock_version}, the version of this engine definition's hash-locked runtime, so the runtime installs by name and its dependencies resolve at run time. For a reproducible install, remove the workflow's engine.version or import a revision of the definition that pins ${GH_AW_ENGINE_VERSION}."
        # Pax's published `-p` command is the headless interface used by this
        # engine. The agent hooks and MCP composition require Pydantic AI 2.54, and
        # GITHUB_COPILOT_INTEGRATION_ID below requires 2.59.
        python3 -P -m pip install --quiet --user --disable-pip-version-check "pydantic-ai-harness[coder]==${GH_AW_ENGINE_VERSION}" "pydantic-ai-pax==${GH_AW_ENGINE_VERSION}" "pydantic-ai-slim[anthropic,openai,mcp,spec]>=2.59.0" "cryptography>=48.0.1"
        # Logfire 4.39.0 is pydantic-ai-slim's compatibility floor, which the
        # engine's OTLP export needs.
        if [ -n "${OTEL_EXPORTER_OTLP_ENDPOINT:-}" ]; then
          python3 -P -m pip install --quiet --user --disable-pip-version-check "logfire>=4.39.0"
        fi
      fi
      "$HOME/.local/bin/pax" --help
      python3 -P -c "from pydantic_ai_harness import Coder"
engine:
  id: pydantic-ai
  version: "0.81.0"
  display-name: Pydantic AI
  description: Pax headless runner for Pydantic AI agents with MCP tool support
  mcp: true
  # gh-aw's threat-detection job runs only on its built-in engines, so a custom engine
  # names the one it runs on. Without this key gh-aw falls back to `copilot` anyway
  # and warns on every compile. A workflow's `safe-outputs.threat-detection.engine`
  # overrides it. The key needs gh-aw v0.89.0 or newer: older compilers reject any
  # engine key they do not know.
  detection-engine: copilot
  provider:
    name: github
  behaviors:
    secret-strategy: universal-llm-consumer
    # Repository paths gh-aw treats as this engine's configuration: it protects them
    # from pull-request modification and derives the inline sub-agent and skill
    # directories from the first prefix (.pydantic-ai/agents, .pydantic-ai/skills).
    # The engine itself writes nothing into the checkout.
    manifest:
      files:
        - AGENTS.md
      path-prefixes:
        - .pydantic-ai/
    network:
      defaults:
        - host.docker.internal
        - github.com
        - raw.githubusercontent.com
        - api.github.com
        - objects.githubusercontent.com
        - pypi.org
        - files.pythonhosted.org
      provider-domains:
        copilot: api.githubcopilot.com
        anthropic: api.anthropic.com
        openai: api.openai.com
        codex: api.openai.com
    execution:
      command-name: pax
      step-name: Execute Pydantic AI CLI
      model-env-var: PAI_MODEL
      write-timestamp: true
      provider-env-mode: universal-llm-consumer
      protected-session-capture: true
    harness-script: |
      const { accessSync, chmodSync, constants, existsSync, mkdtempSync, readFileSync, writeFileSync, writeSync } = require("fs");
      const { homedir, tmpdir } = require("os");
      const { join, resolve } = require("path");
      const { fetchAWFReflect, resolveProviderEndpointFromReflect, deriveBaseUrlFromModelsURL } = require("./awf_reflect.cjs");

      // gh-aw passes `execution.command-name` (or a workflow's `engine.command`)
      // first, then `execution.args`. The name is not spawned -- the CLI is started
      // by the interpreter that owns the install, see LAUNCHER below -- so only the
      // arguments after it are forwarded.
      const commandArgs = process.argv.slice(3);
      // execve does not drain Node's buffered stdout writes.
      const log = message => writeSync(1, `[pydantic-ai] ${message}\n`);

      // AWF protects the captured file on the host. The Node setup process must
      // also leave the process tree before agent tools run: a same-UID tool can
      // reopen a surviving parent's stderr pipe through /proc and replace the
      // public-key header. The Python recorder writes to stderr directly after
      // protecting itself against /proc access.
      // The capture descriptor can arrive non-blocking, and its open file description is
      // shared with the processes that started the engine, so the recorder leaves that flag
      // alone. A frame can be larger than the pipe, so each line is written in a loop that
      // takes partial writes and waits for the reader to make room when the pipe is full.
      const RECORDING_MODULE = `import ctypes
      import json
      import os
      import select
      import sys

      from cryptography.hazmat.primitives import serialization
      from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

      if sys.platform == 'linux':
          libc = ctypes.CDLL(None, use_errno=True)
          if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
              raise OSError(ctypes.get_errno(), 'Unable to protect session signing key')
      capture_fd = int(os.environ.pop('GH_AW_SESSION_CAPTURE_FD'))
      os.set_inheritable(capture_fd, False)
      output = os.fdopen(capture_fd, 'wb', buffering=0, closefd=False)
      capture_poller = select.poll()
      capture_poller.register(capture_fd, select.POLLOUT)


      def write_line(line: str) -> None:
          remaining = memoryview(f'{line}\\n'.encode())
          while remaining:
              written = output.write(remaining)
              if written is None:
                  capture_poller.poll()
              else:
                  remaining = remaining[written:]


      key = Ed25519PrivateKey.generate()
      public_key = key.public_key().public_bytes(
          encoding=serialization.Encoding.DER,
          format=serialization.PublicFormat.SubjectPublicKeyInfo,
      ).hex()
      write_line(f'\\x1eGH-AW-SESSION-PUBKEY:{public_key}\\x1e')
      sequence = 0


      def write_event(event: dict[str, object]) -> None:
          global sequence
          payload = json.dumps(event, separators=(',', ':'))
          signature = key.sign(f'{sequence}\\n{payload}'.encode()).hex()
          write_line(f'\\x1eGH-AW-SESSION/{sequence}/{signature} {payload}')
          sequence += 1
      `;

      // `pax -a` takes one target, either an import path or a JSON/YAML agent
      // spec, and the spec format resolves capability names through a closed
      // registry that the harness capabilities are not part of, so the coder
      // composition cannot be expressed as a spec. It is written as a Python
      // module instead: `Coder()` supplies six filesystem and shell tools,
      // repository context and context management.
      //
      // `Coder` acts on the run's workspace, and `LocalWorkspace(".")` makes that
      // the checkout: the launcher runs with the checkout as its working
      // directory. A local workspace hands commands only `PATH`, `HOME` and the
      // locale variables, which is not enough here: AWF's only egress is the
      // proxy named in `HTTPS_PROXY`, and `git commit` needs the identity gh-aw
      // sets in `GIT_AUTHOR_*`. So `env` passes the step's environment on, minus
      // the provider credential variables `Coder`'s shell has always withheld.
      // The AWF sandbox is the isolation boundary.
      //
      // The wrapper loads the gateway's MCP servers with the same public loader
      // and adds them as a dynamic toolset so agent-defined toolsets remain active.
      const AGENT_MODULE = `import importlib
      import json
      import os
      import sys
      from datetime import datetime, timezone
      from fnmatch import fnmatchcase
      from importlib.util import find_spec
      from pathlib import Path

      import pydantic_core
      import gh_aw_recording as _recording
      from pydantic_ai import Agent, RunContext
      from pydantic_ai.capabilities import LocalWorkspace
      from pydantic_ai.messages import (
          AgentStreamEvent,
          FunctionToolCallEvent,
          FunctionToolResultEvent,
          NativeToolCallPart,
          NativeToolReturnPart,
          OutputToolCallEvent,
          OutputToolResultEvent,
          PartDeltaEvent,
          PartEndEvent,
          PartStartEvent,
          RetryPromptPart,
          TextPart,
          TextPartDelta,
          ThinkingPart,
          ThinkingPartDelta,
      )
      from pydantic_ai.toolsets import CombinedToolset
      from pydantic_ai.usage import RunUsage
      from pydantic_ai_harness import Coder
      from pydantic_ai_harness.shell import LLM_API_KEY_ENV_PATTERNS

      _run_id: str | None = None
      _sequence = 0
      _usage: RunUsage | None = None
      _session_id: str | None = None
      _model: str | None = None
      _started = False
      _finished = False
      _partial: dict[int, tuple[str, str]] = {}
      _native_tool_call_ends: set[tuple[int, int]] = set()
      _pending_native_return: tuple[int, int, dict[str, object]] | None = None


      def _json_value(value: object) -> object:
          return pydantic_core.to_jsonable_python(value, bytes_mode='base64', inf_nan_mode='null')


      def _emit(event_type: str, data: dict[str, object]) -> None:
          global _sequence
          event: dict[str, object] = {
              'type': event_type,
              'data': data,
              'parentId': None,
              'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
          }
          if _run_id is not None:
              event['id'] = f'pydantic-ai-{_run_id}-{_sequence}'
              _sequence += 1
          if _session_id is not None:
              event['session_id'] = _session_id
          _recording.write_event(_json_value(event))


      def _flush_pending_native_return() -> None:
          global _pending_native_return
          if _pending_native_return is not None:
              _, _, data = _pending_native_return
              _emit('tool.execution_complete', data)
              _pending_native_return = None


      class _SessionRecorder:
          def observe(self, ctx: RunContext[object], event: AgentStreamEvent) -> None:
              global _run_id, _usage, _session_id, _model, _started, _pending_native_return
              if ctx.run_id is None:
                  return
              if _run_id is None:
                  _run_id = ctx.run_id
                  _session_id = ctx.conversation_id
              if ctx.run_id != _run_id:
                  return
              _usage = ctx.usage
              _model = ctx.model_id or ctx.model.model_name
              if not _started:
                  initial: dict[str, object] = {'sourceEngine': 'pydantic-ai', 'model': _model, 'cwd': os.getcwd()}
                  if _session_id is not None:
                      initial['sessionId'] = _session_id
                  _emit('session.init', initial)
                  if ctx.prompt is not None:
                      _emit('user.message', {'content': _json_value(ctx.prompt)})
                  _started = True

              if _pending_native_return is not None:
                  pending_step, pending_index, _ = _pending_native_return
                  is_same_native_return = (
                      isinstance(event, PartStartEvent)
                      and isinstance(event.part, NativeToolReturnPart)
                      and (ctx.run_step, event.index) == (pending_step, pending_index)
                  )
                  if not is_same_native_return:
                      _flush_pending_native_return()

              if isinstance(event, (FunctionToolCallEvent, OutputToolCallEvent)) or (
                  isinstance(event, PartEndEvent) and isinstance(event.part, NativeToolCallPart)
              ):
                  native = isinstance(event, PartEndEvent)
                  if native:
                      _partial.pop(event.index, None)
                      # Anthropic's block-stop normalization replaces this part with another same-index PartStartEvent.
                      # Scope deduplication to this response so a later index reuse is recorded.
                      native_end = (ctx.run_step, event.index)
                      if native_end in _native_tool_call_ends:
                          return
                      _native_tool_call_ends.add(native_end)
                      part = event.part
                      tool_call_id = part.tool_call_id
                  else:
                      part = event.part
                      tool_call_id = event.tool_call_id
                  input_value = _json_value(part.args)
                  if isinstance(part.args, str):
                      try:
                          input_value = json.loads(part.args)
                      except json.JSONDecodeError:
                          pass
                  data: dict[str, object] = {
                      'toolCallId': tool_call_id,
                      'toolName': part.tool_name,
                      'input': input_value,
                  }
                  if isinstance(event, OutputToolCallEvent):
                      data['sourceType'] = 'output_tool'
                  elif native:
                      data['sourceType'] = 'native_tool'
                  _emit('tool.execution_start', data)
              elif isinstance(event, (FunctionToolResultEvent, OutputToolResultEvent)) or (
                  isinstance(event, PartStartEvent) and isinstance(event.part, NativeToolReturnPart)
              ):
                  native = isinstance(event, PartStartEvent)
                  if native:
                      _partial.pop(event.index, None)
                  part = event.part
                  # TODO(v3): remove RetryPromptPart; releases before 2.57 emit it for a tool retry
                  if isinstance(part, RetryPromptPart) or part.outcome == 'retried':
                      success = False
                      status = 'retry'
                      output = None
                      error = _json_value(part.content)
                      tool_name = part.tool_name
                  else:
                      success = part.outcome == 'success'
                      status = part.outcome
                      output = _json_value(part.content)
                      error = None if success else _json_value(part.content)
                      tool_name = part.tool_name
                  data: dict[str, object] = {
                      'toolCallId': part.tool_call_id if native else event.tool_call_id,
                      'toolName': tool_name,
                      'success': success,
                      'status': status,
                  }
                  if status != 'retry':
                      data['output'] = output
                  if error is not None:
                      data['error'] = error
                  if isinstance(event, OutputToolResultEvent):
                      data['sourceType'] = 'output_tool'
                  elif native:
                      data['sourceType'] = 'native_tool'
                  if native:
                      # Native returns have no PartEndEvent; same-index starts replace their payload.
                      _pending_native_return = (ctx.run_step, event.index, data)
                  else:
                      _emit('tool.execution_complete', data)
              elif isinstance(event, PartStartEvent):
                  if isinstance(event.part, TextPart):
                      _partial[event.index] = ('assistant.message', event.part.content)
                  elif isinstance(event.part, ThinkingPart):
                      _partial[event.index] = ('assistant.reasoning', event.part.content)
                  else:
                      _partial.pop(event.index, None)
              elif isinstance(event, PartDeltaEvent):
                  delta = event.delta
                  if isinstance(delta, TextPartDelta):
                      _partial[event.index] = (
                          'assistant.message',
                          _partial.get(event.index, ('', ''))[1] + delta.content_delta,
                      )
                  elif isinstance(delta, ThinkingPartDelta):
                      if delta.content_delta is not None:
                          _partial[event.index] = (
                              'assistant.reasoning',
                              _partial.get(event.index, ('', ''))[1] + delta.content_delta,
                          )
              elif isinstance(event, PartEndEvent):
                  _partial.pop(event.index, None)
                  if isinstance(event.part, TextPart):
                      _emit('assistant.message', {'content': event.part.content})
                  elif isinstance(event.part, ThinkingPart):
                      _emit('assistant.reasoning', {'content': event.part.content})

          def finish(self, exit_code: int, metadata: dict[str, object] | None = None) -> None:
              global _finished
              if _finished:
                  return
              _flush_pending_native_return()
              _finished = True
              if _partial and exit_code != 0:
                  for event_type, content in _partial.values():
                      _emit(event_type, {'content': content, 'partial': True})
                  print('[pydantic-ai] preserving partial streamed content after failure', file=sys.stderr, flush=True)
              usage: dict[str, int] | None = None
              if _usage is not None:
                  usage = {'input_tokens': _usage.input_tokens, 'output_tokens': _usage.output_tokens}
                  if _usage.cache_write_tokens:
                      usage['cache_creation_input_tokens'] = _usage.cache_write_tokens
                  if _usage.cache_read_tokens:
                      usage['cache_read_input_tokens'] = _usage.cache_read_tokens
                  if _usage.cache_write_tokens or _usage.cache_read_tokens:
                      usage['input_tokens_include_cache'] = True
              result: dict[str, object] = {'status': 'success' if exit_code == 0 else 'failure', 'sourceType': 'pydantic-ai'}
              if metadata is not None:
                  result['metadata'] = _json_value(metadata)
              if usage is not None:
                  result['usage'] = usage
              _emit('session.result', result)


      _configured_agent = os.environ.get('PAI_AGENT')
      agent: Agent[object, object]
      if not _configured_agent:
          _env: dict[str, str] = {
              name: value
              for name, value in os.environ.items()
              if not any(fnmatchcase(name, pattern) for pattern in LLM_API_KEY_ENV_PATTERNS)
          }
          agent = Agent(name='coder', capabilities=[LocalWorkspace('.', env=_env), Coder()])
      elif _configured_agent.lower().endswith(('.json', '.yaml', '.yml')):
          agent = Agent.from_file(_configured_agent)
      else:
          _module_name, _separator, _attribute = _configured_agent.rpartition(':')
          if not _separator:
              _module_name, _separator, _attribute = _configured_agent.rpartition('.')
          if not _separator:
              raise ValueError(
                  f'PAI_AGENT expects MODULE:ATTRIBUTE, MODULE.ATTRIBUTE, or a JSON/YAML file; got {_configured_agent!r}'
              )
          # The checkout joins sys.path, after installed packages, only when nothing installed has the target's
          # top-level name, because the agent imports some dependencies after this point. Then an installed module
          # or regular package wins, but a namespace package nothing has imported yet can lose to a checkout
          # package. A checkout target whose top-level name is also installed is not found.
          _top_level = _module_name.partition('.')[0]
          if _top_level not in sys.modules and find_spec(_top_level) is None:
              sys.path.append(os.getcwd())
          agent = getattr(importlib.import_module(_module_name), _attribute)
          if not isinstance(agent, Agent):
              raise TypeError(f'{_configured_agent} does not refer to a pydantic_ai.Agent')

      _recorder = _SessionRecorder()
      agent.on_event(_recorder.observe)

      _mcp_config = os.environ.get('GH_AW_MCP_CONFIG')
      if _mcp_config and Path(_mcp_config).is_file():
          from pydantic_ai.mcp import load_mcp_toolsets

          _mcp_toolsets = load_mcp_toolsets(_mcp_config)

          @agent.toolset(per_run_step=False)
          def _gateway_toolset(ctx: RunContext[object]) -> CombinedToolset[object]:
              del ctx
              return CombinedToolset(_mcp_toolsets)
      `;
      const DEFAULT_AGENT = "gh_aw_agent:agent";

      // Preload the installed runner before the wrapper resolves PAI_AGENT, which
      // can append the checkout to sys.path. The wrapper is cached before Pax
      // resolves -a, so agent code imports once and import failures retain their
      // traceback.
      const LAUNCHER = `import importlib
      import json
      import os
      import runpy
      import sys
      from datetime import datetime, timezone
      from pathlib import Path

      capture_fd = os.dup(2)
      os.set_inheritable(capture_fd, False)
      os.dup2(1, 2)
      os.environ['GH_AW_SESSION_CAPTURE_FD'] = str(capture_fd)
      import gh_aw_recording

      target, prompt_file, *cli_args = sys.argv[1:]
      if os.environ.pop('GH_AW_PREWRITTEN_NOOP', '') == '1':
          gh_aw_recording.write_event({
              'type': 'session.result',
              'data': {'status': 'success', 'sourceType': 'pydantic-ai'},
              'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
          })
          raise SystemExit(0)
      module, separator, attribute = target.rpartition(':')
      original_stdout = sys.stdout
      stdout_sink = open(os.devnull, 'w')
      sys.stdout = stdout_sink
      exit_code = 0
      agent_module = None
      telemetry_enabled = False
      metadata = None
      try:
          importlib.import_module('pydantic_ai_pax')
          telemetry_path = os.environ.get('PAI_OTEL_EXPORT_PATH')
          if telemetry_path or os.environ.get('OTEL_EXPORTER_OTLP_ENDPOINT'):
              import atexit
              import tempfile
              import logfire

              # Ignore checkout configuration and credentials. Exporters shut down
              # before this private directory is removed.
              logfire_dir = tempfile.TemporaryDirectory(prefix='gh-aw-logfire-', dir='/tmp')
              atexit.register(logfire_dir.cleanup)
              processors = None
              if telemetry_path:
                  from opentelemetry.exporter.otlp.json.file import FileSpanExporter
                  from opentelemetry.sdk.trace.export import SimpleSpanProcessor

                  telemetry_fd = os.open(
                      telemetry_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, 'O_NOFOLLOW', 0), 0o600
                  )
                  telemetry_output = os.fdopen(telemetry_fd, 'w', encoding='utf-8')
                  atexit.register(telemetry_output.close)
                  processors = [SimpleSpanProcessor(FileSpanExporter(stream=telemetry_output))]
              logfire.configure(
                  send_to_logfire=False if telemetry_path else 'if-token-present',
                  additional_span_processors=processors,
                  metrics=False if telemetry_path else None,
                  console=False,
                  distributed_tracing=True,
                  config_dir=logfire_dir.name,
                  data_dir=logfire_dir.name,
              )
              logfire.instrument_pydantic_ai()
              telemetry_enabled = True
              traceparent = os.environ.get('TRACEPARENT')
              if traceparent:
                  from opentelemetry.context import attach
                  from opentelemetry.propagate import extract

                  attach(extract({'traceparent': traceparent}))

          if not separator:
              raise ValueError(f'Expected MODULE:ATTRIBUTE, got {target!r}')
          agent_module = importlib.import_module(module)
          loaded = getattr(agent_module, attribute)
          from pydantic_ai import Agent

          if not isinstance(loaded, Agent):
              raise TypeError(f'{target} is {type(loaded).__name__}, not pydantic_ai.Agent')
          metadata_target = os.environ.get('PAI_RESULT_METADATA')
          if metadata_target:
              metadata_module, metadata_separator, metadata_attribute = metadata_target.rpartition(':')
              if not metadata_separator:
                  raise ValueError('PAI_RESULT_METADATA expects MODULE:ATTRIBUTE')
              loaded_metadata = getattr(importlib.import_module(metadata_module), metadata_attribute)
              if not isinstance(loaded_metadata, dict) or not all(isinstance(key, str) for key in loaded_metadata):
                  raise TypeError('PAI_RESULT_METADATA must refer to a dictionary with string keys')
              metadata = loaded_metadata
          # Pax runs on the environment this step prepared. Set after the agent module imports, so the
          # step environment the default agent hands its commands stays as it was.
          os.environ['PYTHON_DOTENV_DISABLED'] = '1'
          # Read in-process: workflow context can exceed the OS argv limit.
          sys.argv = ['pax', *cli_args, '-p', Path(prompt_file).read_text(encoding='utf-8')]
          runpy.run_module('pydantic_ai_pax', run_name='__main__', alter_sys=True)
      except SystemExit as exc:
          if isinstance(exc.code, int):
              exit_code = exc.code
          elif exc.code is not None:
              exit_code = 1
          raise
      except BaseException:
          exit_code = 1
          raise
      finally:
          sys.stdout = original_stdout
          try:
              if telemetry_enabled:
                  logfire.force_flush()
              result_emitted = False
              try:
                  recorder = getattr(agent_module, '_recorder', None)
                  if recorder is not None:
                      recorder.finish(exit_code, metadata)
                      result_emitted = True
              except Exception as exc:
                  print(f'[pydantic-ai] Unable to finish session recording: {exc}', file=sys.stderr)
              if not result_emitted:
                  event = {
                      'type': 'session.result',
                      'data': {'status': 'success' if exit_code == 0 else 'failure', 'sourceType': 'pydantic-ai'},
                      'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
                  }
                  if metadata is not None:
                      # Unserializable metadata would cost the run its terminal record and usage.
                      try:
                          json.dumps(metadata)
                      except (TypeError, ValueError) as exc:
                          print(f'[pydantic-ai] Omitting result metadata that is not JSON: {exc}', file=sys.stderr)
                      else:
                          event['data']['metadata'] = metadata
                  try:
                      gh_aw_recording.write_event(event)
                  except Exception as exc:
                      print(f'[pydantic-ai] Unable to emit the session result: {exc}', file=sys.stderr)
          finally:
              stdout_sink.close()
      `;

      const main = async () => {
        // A step that runs before this one can end the run by writing a `noop` to
        // safe outputs. gh-aw's built-in harnesses then exit before starting the
        // engine, so no model time is spent (gh-aw's cost-management reference,
        // "Skip the Agent When It Is Not Needed"). The file is read the way their
        // `hasNoopInSafeOutputs` reads it: a missing or unreadable file and lines
        // that are not JSON hold no `noop`.
        const safeOutputs = process.env.GH_AW_SAFE_OUTPUTS;
        let safeOutputLines = [];
        try {
          if (safeOutputs) safeOutputLines = readFileSync(safeOutputs, "utf8").split("\n");
        } catch {
          // A missing or unreadable file holds no noop.
        }
        const hasNoop = safeOutputLines.some(line => {
          try {
            return JSON.parse(line)?.type === "noop";
          } catch {
            return false;
          }
        });
        if (hasNoop) {
          log(`skipping the engine: an earlier step wrote a noop to ${safeOutputs}`);
        }

        const workspace = process.env.GITHUB_WORKSPACE;
        if (!hasNoop && !workspace) throw new Error("GITHUB_WORKSPACE is required");
        const promptFile = process.env.GH_AW_PROMPT;
        if (!hasNoop && !promptFile) throw new Error("GH_AW_PROMPT is required");
        if (process.env.GH_AW_PROTECTED_SESSION_CAPTURE !== "1") {
          throw new Error(
            "This Pydantic AI engine requires a gh-aw runtime with protected session capture; " +
              "upgrade gh-aw and recompile the workflow lockfile."
          );
        }

        // Neither the generated module nor the gateway's MCP config is written into
        // the checkout. A file committed at a path the engine reads is
        // repository-controlled input to a process that runs with the gateway's
        // credentials: an `mcp.json` there can name a stdio server for the CLI to
        // spawn, and a package there shadows an installed one for the whole run. The
        // module goes to a private directory created inside the sandbox; the config
        // adapter writes on the host into the `${RUNNER_TEMP}/gh-aw` tree that the
        // agent step mounts read-only, where gh-aw's own Claude and Codex converters
        // write theirs.
        //
        // The generated module wraps the default agent, an imported Agent, or a
        // JSON/YAML spec so each form gets identical recording and MCP behavior.
        const configuredAgent = process.env.PAI_AGENT;
        const agentTarget = DEFAULT_AGENT;
        const moduleDir = mkdtempSync(join(tmpdir(), "gh-aw-pydantic-ai-"));
        const agentModulePath = join(moduleDir, "gh_aw_agent.py");
        const recordingModulePath = join(moduleDir, "gh_aw_recording.py");
        writeFileSync(agentModulePath, AGENT_MODULE, { mode: 0o600 });
        chmodSync(agentModulePath, 0o600);
        writeFileSync(recordingModulePath, RECORDING_MODULE, { mode: 0o600 });
        chmodSync(recordingModulePath, 0o600);

        const env = { ...process.env };
        delete env.GH_AW_SESSION_CAPTURE_FD;
        // `pip install --user` puts `pax` here. The runner tool cache that holds
        // `uv` and the interpreter's own bin directory is under /opt, which the
        // sandbox exposes read-only, but the home directory is where the CLI and
        // its user site-packages actually live.
        //
        // Which interpreter owns those user site-packages matters: only the one
        // that ran the pre-agent `pip install --user` can import them, and the
        // sandbox prelude prepends every `bin` directory under the runner tool
        // cache (which caches several Python versions), so a bare `python3`
        // there resolves by `find` order rather than to the installing
        // interpreter. `actions/setup-python` names that one in `pythonLocation`;
        // putting its `bin` on PATH also gives the agent's own shell tool a
        // `python3` that can see the installed packages.
        const pythonBin = process.env.pythonLocation ? join(process.env.pythonLocation, "bin") : "";
        env.PATH = [join(homedir(), ".local", "bin"), pythonBin, process.env.PATH || ""].filter(Boolean).join(":");
        let python = pythonBin ? join(pythonBin, "python3") : "";
        if (!python) {
          // execve requires an absolute path; spawn previously searched PATH.
          for (const directory of env.PATH.split(":")) {
            const candidate = resolve(directory || ".", "python3");
            try {
              accessSync(candidate, constants.X_OK);
              python = candidate;
              break;
            } catch {
              // Keep searching PATH.
            }
          }
          if (!python) throw new Error("python3 is missing from PATH");
        }
        // The module is reached through PYTHONPATH rather than by importing it as a
        // package, and prepending keeps a caller-supplied PYTHONPATH usable. That
        // path is trusted in-process configuration: Python can import from it at
        // startup, before the recorder protects its signing key.
        //
        // The wrapper appends the checkout to sys.path, after installed packages,
        // only when nothing installed has an imported PAI_AGENT's top-level name.
        // A checkout target whose top-level name is also installed is not found.
        env.PYTHONPATH = [moduleDir, process.env.PYTHONPATH || ""].filter(Boolean).join(":");
        if (hasNoop) {
          env.GH_AW_PREWRITTEN_NOOP = "1";
          process.execve(python, [python, "-P", "-c", LAUNCHER, agentTarget, promptFile || ""], env);
          return;
        }
        if (process.env.OTEL_EXPORTER_OTLP_ENDPOINT) {
          // Traces-only backends return 404 noise for metrics and logs. A workflow
          // can override either default when its backend accepts those signals.
          if (!env.OTEL_METRICS_EXPORTER) env.OTEL_METRICS_EXPORTER = "none";
          if (!env.OTEL_LOGS_EXPORTER) env.OTEL_LOGS_EXPORTER = "none";
        }
        delete env.COPILOT_GITHUB_TOKEN;

        const provider = process.env.GH_AW_LLM_PROVIDER;
        const configuredBaseUrl = process.env.PAI_BASE_URL;

        // The client sends the model name verbatim, minus the provider marker that
        // selects one of its clients. The bare model ID reaches the api-proxy,
        // which steers to the configured provider by the port it is reached on, not
        // by a prefix in the model name: Copilot rejects `copilot/<model>` with
        // `model_not_supported`.
        // Only the first segment is the provider. Stripping greedily would eat an
        // org namespace out of ids like `meta-llama/Llama-3.1`, so this mirrors the
        // `SplitN(model, "/", 2)` gh-aw itself uses to read the provider off.
        if (!env.PAI_MODEL) throw new Error("PAI_MODEL is required");
        const modelProvider = env.PAI_MODEL.split("/", 1)[0].trim().toLowerCase();
        const requestedModel = env.PAI_MODEL.replace(/^[^/]*\//, "");
        // The api-proxy's Anthropic backend forwards the request path to
        // api.anthropic.com unchanged and rewrites Messages-shaped bodies; it does
        // not translate Chat Completions into Messages. So `anthropic/` is addressed
        // with the Messages API: `anthropic:` on `-m`, and ANTHROPIC_BASE_URL for
        // the endpoint. The Copilot and Codex backends are OpenAI-shaped and stay on
        // Chat Completions. `copilot/` runs on the `github-copilot:` model, which
        // applies Copilot's per-family profiles and reads the thinking its Claude
        // and Gemini models return in `reasoning_text`. `PAI_BASE_URL` names a
        // generic Chat Completions endpoint by definition, so it keeps every
        // provider on `openai-chat:`.
        const useMessagesAPI = !configuredBaseUrl && modelProvider === "anthropic";
        const useCopilotAPI = !configuredBaseUrl && modelProvider === "copilot";
        // The dotted-alias rewrite describes the api-proxy's Copilot backend,
        // which publishes Copilot's Claude models under dotted IDs. Every other
        // destination (the anthropic and openai backends, or an endpoint named
        // by PAI_BASE_URL) gets the id the workflow wrote: a model actually
        // called `claude-sonnet-4-5` there has to arrive as that.
        const model = useCopilotAPI
          ? requestedModel.replace(/^(claude-(?:haiku|sonnet|opus)-\d+)-(\d+)$/, "$1.$2")
          : requestedModel;

        // `PAI_BASE_URL` points the engine at an OpenAI-compatible endpoint of the
        // workflow's choosing instead of the AWF api-proxy. Two constraints shape
        // it.
        //
        // It has to be a variable of this definition's own, because AWF sets the
        // backend's own base URL variable on this step itself (OPENAI_BASE_URL, or
        // ANTHROPIC_BASE_URL for the anthropic backend), pointing at the api-proxy
        // on host.docker.internal whenever the firewall is enabled, so its presence
        // cannot carry the workflow's intent, and reading it as intent is what
        // made the pre-#52843 definition pick the wrong endpoint.
        //
        // There is deliberately no matching key knob. gh-aw excludes any
        // `engine.env` value holding a secret from the agent sandbox
        // (`awf --exclude-env`), so a credential cannot be delivered here at all
        // and the API key below stays the placeholder. The endpoint therefore
        // has to accept that placeholder, or be fronted by something upstream of
        // the agent that adds the real credential.
        let baseUrl = configuredBaseUrl || (useMessagesAPI ? process.env.ANTHROPIC_BASE_URL : process.env.OPENAI_BASE_URL);
        if (!configuredBaseUrl) {
          // Only /reflect discovery needs the provider: it selects which of the
          // api-proxy's configured endpoints to use. A caller-supplied base URL
          // names the endpoint outright, so demanding a provider alongside it
          // would reject a complete configuration.
          if (!provider) throw new Error("GH_AW_LLM_PROVIDER is required");
          if (process.env.AWF_REFLECT_ENABLED === "1") {
            const result = await fetchAWFReflect({ logger: log });
            if (!result.ok || !result.reflectData) {
              throw new Error(`Unable to discover the Pydantic AI LLM endpoint from /reflect: ${result.reason || "empty response"}`);
            }
            const endpoint = resolveProviderEndpointFromReflect({
              provider,
              reflectData: result.reflectData,
              logger: log,
            });
            if (!endpoint?.baseUrl) {
              throw new Error(`No configured /reflect endpoint found for provider ${provider}`);
            }
            baseUrl = endpoint.baseUrl;
            const reflectedEndpoint = result.reflectData.endpoints?.find(
              entry => entry?.configured === true && entry.provider === endpoint.endpointProvider
            );
            if (!useMessagesAPI && typeof reflectedEndpoint?.models_url === "string") {
              // `endpoint.baseUrl` is the models-listing origin, while the
              // OpenAI-compatible client posts to `<base>/chat/completions`, so the
              // path prefix carried by models_url (`/v1` on some providers) has to
              // come along. This helper applies the same api-proxy ->
              // host.docker.internal rewrite.
              //
              // The Anthropic client keeps the origin instead: it appends
              // `/v1/messages` itself, so carrying the prefix over would post to
              // `/v1/v1/messages`.
              baseUrl = deriveBaseUrlFromModelsURL(reflectedEndpoint.models_url);
            }
          }
        }
        if (!baseUrl) {
          throw new Error(
            `Pydantic AI requires AWF endpoint discovery, PAI_BASE_URL or ${useMessagesAPI ? "ANTHROPIC_BASE_URL" : "OPENAI_BASE_URL"}`
          );
        }
        // The AWF api-proxy injects the real upstream credentials and ignores the
        // inbound key, but no client constructs itself without one. Setting it
        // also replaces whatever key this step inherited, so the agent process holds
        // the placeholder rather than a provider credential. gh-aw gives the copilot
        // backend both its own pair and the OpenAI-compatible one, so both are set
        // there: the Copilot model reads its own, and an OpenAI-compatible client an
        // agent builds itself keeps reaching the proxy.
        if (useMessagesAPI) {
          env.ANTHROPIC_BASE_URL = baseUrl;
          env.ANTHROPIC_API_KEY = "awf-anthropic-proxy";
        } else {
          env.OPENAI_BASE_URL = baseUrl;
          env.OPENAI_API_KEY = "awf-copilot-proxy";
          if (useCopilotAPI) {
            env.GITHUB_COPILOT_BASE_URL = baseUrl;
            env.GITHUB_COPILOT_API_KEY = "awf-copilot-proxy";
            // Copilot rejects a personal access token on a request carrying the
            // provider's default `vscode-chat` integration id. The api-proxy keeps an
            // inbound id rather than injecting its own, so the engine sends the id
            // the proxy would otherwise add.
            env.GITHUB_COPILOT_INTEGRATION_ID = "agentic-workflows";
          }
        }

        // `-m` is always passed: the composed agent carries no model, and without
        // the flag the CLI falls back to its own default,
        // billing a model the workflow never asked for. gh-aw validates
        // `provider/model` at compile time, so PAI_MODEL is set for every compiled
        // workflow, and the throw above covers any other invocation.
        //
        // An explicit `-m` also replaces the model a loaded agent declares, so a
        // `PAI_AGENT` agent runs on the workflow's `engine.model` whatever it was
        // constructed with. That is what routes it through the endpoint above.
        const cliArgs = [
          ...commandArgs,
          "-a", agentTarget,
          "-m", `${useMessagesAPI ? "anthropic" : useCopilotAPI ? "github-copilot" : "openai-chat"}:${model}`,
        ];
        // The config adapter writes this file only for a workflow that configures
        // MCP tools, so its
        // absence has to mean "no servers" rather than an error. The
        // `RUNNER_TEMP || "/tmp"` fallback is the one gh-aw's own converters use, and
        // the adapter resolves this path by the same expression.
        const mcpConfig = join(process.env.RUNNER_TEMP || "/tmp", "gh-aw", "mcp-config", "mcp-servers.json");
        delete env.GH_AW_MCP_CONFIG;
        if (existsSync(mcpConfig)) env.GH_AW_MCP_CONFIG = mcpConfig;
        // Log only endpoint origins because userinfo and query parameters can
        // contain credentials, and workflow run logs are not private.
        const originForLog = url => {
          try {
            return new URL(url).origin;
          } catch {
            return "(unparsable)";
          }
        };
        const otlpEndpoint = process.env.OTEL_EXPORTER_OTLP_ENDPOINT;
        log(
          `provider=${configuredBaseUrl ? "(PAI_BASE_URL)" : provider} model=${model} baseUrl=${originForLog(baseUrl)}` +
            (configuredAgent ? ` agent=${configuredAgent}` : "") +
            (otlpEndpoint ? ` otlp=${originForLog(otlpEndpoint)}` : "")
        );
        // The target is passed twice on purpose: once for LAUNCHER, which imports it
        // and hands the CLI a module already in sys.modules, and once as the `-a`
        // the CLI parses for itself.
        if (typeof process.execve !== "function") {
          throw new Error("Pydantic AI protected session capture requires a Node runtime with process.execve");
        }
        process.chdir(workspace);
        process.execve(python, [python, "-P", "-c", LAUNCHER, agentTarget, promptFile, ...cliArgs], env);
      };

      main().catch(error => {
        log(error instanceof Error ? error.message : String(error));
        process.exitCode = typeof error?.exitCode === "number" && error.exitCode !== 0 ? error.exitCode : 1;
      });
    mcp:
      config-path: ${RUNNER_TEMP}/gh-aw/mcp-config/mcp-servers.json
      config-adapter: |
        // Renders the MCP gateway's configuration as the Claude-style
        // `mcpServers` document that `pydantic_ai.mcp.load_mcp_toolsets` reads,
        // which the wrapper loads as dynamic toolsets. Only HTTP entries
        // are carried: `load_mcp_toolsets` can host stdio
        // servers too, but the gateway already fronts every configured server
        // over HTTP, and CLI-mounted servers are excluded because the agent
        // reaches those as executables on PATH instead.
        const fs = require("fs");
        const path = require("path");

        const requireEnvVar = name => {
          const value = process.env[name];
          if (!value) throw new Error(`${name} environment variable is required`);
          return value;
        };

        const gatewayOutputPath = requireEnvVar("MCP_GATEWAY_OUTPUT");
        const gatewayDomain = process.env.MCP_GATEWAY_DOMAIN || "host.docker.internal";
        const gatewayPort = requireEnvVar("MCP_GATEWAY_PORT");
        const gatewayURL = `http://${gatewayDomain}:${gatewayPort}`;

        let cliServers;
        try {
          cliServers = new Set(JSON.parse(process.env.GH_AW_MCP_CLI_SERVERS || "[]"));
        } catch (error) {
          throw new Error(`Failed to parse GH_AW_MCP_CLI_SERVERS: ${error instanceof Error ? error.message : String(error)}`);
        }

        const gatewayOutput = JSON.parse(fs.readFileSync(gatewayOutputPath, "utf8"));
        const rawServers = gatewayOutput.mcpServers;
        const servers = rawServers && typeof rawServers === "object" && !Array.isArray(rawServers) ? rawServers : {};

        const mcpServers = {};
        for (const [name, entry] of Object.entries(servers)) {
          if (cliServers.has(name) || !entry || typeof entry !== "object") continue;
          if (typeof entry.url !== "string") {
            console.log(`Skipping MCP server ${name}: the Pydantic AI engine only supports HTTP MCP servers`);
            continue;
          }
          const server = { url: entry.url.replace(/^http:\/\/[^/]+\/mcp\//, `${gatewayURL}/mcp/`) };
          if (entry.headers && typeof entry.headers === "object") server.headers = entry.headers;
          mcpServers[name] = server;
        }

        // This script runs on the host runner, in the Start MCP Gateway step, so it
        // writes where that step already created a directory and where the agent step
        // mounts `${RUNNER_TEMP}/gh-aw` read-only -- the same file the built-in Claude
        // converter produces, which is also the path gh-aw's log redaction scans for
        // the gateway bearer token. The harness script resolves it by the same
        // expression. Keeping it out of the checkout is what stops a committed
        // `mcp.json` from reaching the wrapper; see the harness script.
        const configPath = path.join(process.env.RUNNER_TEMP || "/tmp", "gh-aw", "mcp-config", "mcp-servers.json");
        fs.mkdirSync(path.dirname(configPath), { recursive: true, mode: 0o700 });
        fs.writeFileSync(configPath, JSON.stringify({ mcpServers }, null, 2), { mode: 0o600 });
        fs.chmodSync(configPath, 0o600);
        console.log(`Wrote ${Object.keys(mcpServers).length} MCP server(s) to ${configPath}`);
    log-parser: |
      const { createPublicKey, verify } = require('crypto');

      function parseLog(logContent) {
        const lines = logContent.split('\n');
        const canonicalTypes = new Set([
          'session.init', 'user.message', 'assistant.message', 'assistant.reasoning',
          'tool.execution_start', 'tool.execution_complete', 'session.result',
        ]);
        let header;
        for (const line of lines) {
          header = line.match(/^\x1eGH-AW-SESSION-PUBKEY:([0-9a-f]{88})\x1e$/);
          if (header) break;
        }
        const records = [];
        let complete = false;
        let invalid = false;
        if (header) {
          let publicKey;
          try {
            publicKey = createPublicKey({
              key: Buffer.from(header[1], 'hex'),
              format: 'der',
              type: 'spki',
            });
            if (publicKey.asymmetricKeyType !== 'ed25519') publicKey = undefined;
          } catch { /* an invalid public key cannot authenticate events */ }
          let expectedSequence = 0;
          for (const line of lines) {
            const frame = line.match(/^\x1eGH-AW-SESSION\/(0|[1-9][0-9]*)\/([0-9a-f]{128}) (\{.*\})$/);
            if (!publicKey || !frame) continue;
            try {
              if (!verify(null, Buffer.from(`${frame[1]}\n${frame[3]}`), publicKey, Buffer.from(frame[2], 'hex'))) continue;
              if (complete || Number(frame[1]) > expectedSequence) {
                invalid = true;
                break;
              }
              if (Number(frame[1]) < expectedSequence) continue;
              const event = JSON.parse(frame[3]);
              if (event && canonicalTypes.has(event.type) && event.data && typeof event.data === 'object' && !Array.isArray(event.data)) {
                records.push(event);
                expectedSequence += 1;
                complete = event.type === 'session.result';
              } else {
                invalid = true;
                break;
              }
            } catch {
              invalid = true;
              break;
            }
          }
        }
        // Unauthenticated pipe bytes and signed model content are data, not
        // workflow commands. Honoring ::add-mask:: from the agent-writable
        // channel would let tools rewrite authenticated canonical content.
        // gh-aw's artifact writer handles masks after verification and rejects
        // structural changes, including status and usage.
        if (invalid || (records.length && !complete)) {
          return {
            markdown: `Incomplete agent recording: ${records.length} authenticated events; no canonical session published.`,
            logEntries: [], diagnosticLogEntries: records, mcpFailures: [], maxTurnsHit: false,
          };
        }
        const logEntries = records;
        const result = logEntries.findLast(event => event.type === 'session.result');
        const usage = result?.data?.usage || {};
        const parts = [];
        if (result?.data?.status) parts.push(`**Status:** ${result.data.status}`);
        if (logEntries.length) {
          const toolCalls = logEntries.filter(event => event.type === 'tool.execution_start').length;
          parts.push(`**Tool calls:** ${toolCalls}`);
        }
        if (usage.input_tokens !== undefined || usage.output_tokens !== undefined) {
          parts.push(`**Tokens:** ${((usage.input_tokens || 0) + (usage.output_tokens || 0)).toLocaleString()}`);
        }
        return { markdown: parts.join(' · ') || 'No recorded agent events.', logEntries, mcpFailures: [], maxTurnsHit: false };
      }
---

<!--
# Pydantic AI

Shared engine definition for Pax headless execution. Import this file and set
`engine: id: pydantic-ai`; gh-aw v1.0.1 or newer with the protected session capture
contract described in `README.md` is required.

```yaml
imports:
  - pydantic/pydantic-ai/src/pydantic_ai_harness/gh-aw/pydantic.md@main
engine:
  id: pydantic-ai
  model: copilot/claude-sonnet-4-5
```

The private wrapper supplies the default `Coder`/`LocalWorkspace` composition or
resolves `PAI_AGENT` once from an imported Agent or JSON/YAML spec. Gateway MCP
tools are added alongside existing tools. The workflow's model and proxy routing
apply to all target forms.

The recorder sends assistant messages, reasoning, tool calls and results (including
native tools), and usage through a non-inheritable descriptor forwarded to engine stderr.
Ordinary child stdout and stderr go to engine stdout. After AWF exits, gh-aw selects the
protected engine-stderr bytes from AWF's attempt metadata; the parser selects their framed
records and writes `agent-session.jsonl`, and the conclusion collects `usage/aw_session.jsonl`.
Import failures and complete interrupted recordings keep their actual failure outcome,
without inferred turns or tool completions. Unterminated interruptions remain diagnostics,
without canonical status or usage. See `README.md` for setup, credentials, and observability.
-->

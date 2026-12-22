---
# Shared public Pax engine with repository workflow policy and Refuseless routing.
# Each workflow declares only engine.model. Keep identity and credentials here:
# gh-aw validates root engine.env before registering imported engines.
#
# OPENAI_BASE_URL MUST be a compile-time literal (not a ${{ vars.* }}
# expression): gh-aw derives the api-proxy target host AND the
# `--openai-api-base-path` from its parsed URL path at compile time. With a
# vars expression the path can't be parsed, so the proxy drops the `/v1`
# prefix and the upstream returns 404. The AWF api-proxy injects `REFUSELESS_API_KEY` as
# `OPENAI_API_KEY`, which AWF excludes from the agent container.
# Refuseless exposes an OpenAI Chat Completions compatible API at https://api.refuseless.com/v1.
#
# The imported definition installs its runtime from the `requirements.txt` it names, which pins every package the
# repository policy needs. `engine.version` below equals that revision's `lock_version`, so the definition takes its
# hash-locked install. The repository policy is staged outside the checkout and selected through the public PAI_AGENT
# seam.
#
# Optional repo variable:
#   GH_AW_REFUSELESS_MODEL — model ID override (default `deepseek-v4.1-flash-fast`), prefixed with `openai/` by each workflow.
# Required secret:
#   REFUSELESS_API_KEY — Refuseless API key injected by the AWF api-proxy.
#
# Usage:
#   imports:
#     - shared/engine-refuseless.md
imports:
  - pydantic/pydantic-ai/src/pydantic_ai_harness/gh-aw/pydantic.md@e2a2da21618b51f292955c0e2e4d4014f0b78177
runtimes:
  uv: {}
network:
  allowed:
    - api.refuseless.com
# Keep existing configurable budgets. AWF also has a fixed 10,000-credit cap.
max-ai-credits: -1
models:
  # USD per million tokens. Verified 2026-12-10 against models.dev
  # (https://github.com/anomalyco/models.dev/blob/dev/providers/refuseless/models/deepseek-v4.1-flash-fast.toml
  # and https://models.dev/api.json `refuseless.models["deepseek-v4.1-flash-fast"]`, sourced from
  # https://refuseless.com/models/deepseek-v4.1-flash-fast and https://refuseless.com/pricing).
  # Refuseless's promotional rates really are $0.01 input / $0.002 cache read / $0.08 output per 1M tokens.
  default-ai-credits-pricing:
    input: 0.01
    cache_read: 0.002
    output: 0.08
  providers:
    openai:
      models:
        deepseek-v4.1-flash-fast:
          # Provider overlays use USD per token (= per-1M rate / 1e6) for actual AWF credit accounting:
          # 0.01 / 1e6 = 0.00000001, 0.002 / 1e6 = 0.000000002, 0.08 / 1e6 = 0.00000008.
          cost:
            input: 0.00000001
            cache_read: 0.000000002
            output: 0.00000008
engine:
  id: pydantic-ai
  version: '0.79.0'
  env:
    OPENAI_BASE_URL: https://api.refuseless.com/v1
    OPENAI_API_KEY: ${{ secrets.REFUSELESS_API_KEY }}
    # `pydantic.md` uses `secret-strategy: universal-llm-consumer`, which otherwise injects
    # `CODEX_API_KEY: ${{ secrets.CODEX_API_KEY || secrets.OPENAI_API_KEY }}` for `openai/` models.
    # Pin it empty so repository OpenAI/Codex secrets are never exposed to this job or sent to Refuseless.
    CODEX_API_KEY: ""
    PAI_AGENT: pydantic_ai_gh_aw_shim.agent:agent
    PAI_RESULT_METADATA: pydantic_ai_gh_aw_shim.agent:result_metadata
    PAI_OTEL_EXPORT_PATH: /tmp/gh-aw/pydantic-ai-private-otel.jsonl
    # Digest of the staged policy sources, from the `Install repository workflow policy` step.
    LOGFIRE_SERVICE_VERSION: ${{ steps.workflow-policy.outputs.service-version }}
    PYTHONPATH: /tmp/gh-aw/workflow-python
    XDG_CONFIG_HOME: /tmp/gh-aw/clai2-config
    GITHUB_WORKFLOW: ${{ github.workflow }}
    PYDANTIC_AI_TRIGGER_EVENT: ${{ github.event_name }}
    PYDANTIC_AI_RUN_ATTEMPT: ${{ github.run_attempt }}
    # A `_KEY` suffix is treated as a secret and removed by the custom-engine sandbox.
    PYDANTIC_AI_TASK_ID: ${{ github.workflow }}:${{ github.event_name }}:${{ github.event.pull_request.number || github.event.issue.number || github.event.workflow_run.head_branch || github.ref_name }}:${{ github.event.pull_request.head.sha || github.event.workflow_run.head_sha || github.sha }}:${{ github.event.comment.id || github.event.issue.id || (github.event_name == 'workflow_dispatch' && github.run_id) || '' }}
    # An outer retry repeats the task and can duplicate investigation or output.
    GH_AW_HARNESS_MAX_RETRIES: "0"
  # One agent run at a time per workflow. gh-aw applies this
  # group by default, but drops it for a workflow with `pull_request*` triggers.
  concurrency:
    group: "gh-aw-pydantic-ai-${{ github.workflow }}"
    queue: max
# gh-aw caps the agent job at 60 minutes and detection at 10 by default. Keep GitHub's
# 360-minute job maximum, so each source's engine step budget fits, and a 20-minute detector.
jobs:
  agent:
    timeout-minutes: 360
  detection:
    timeout-minutes: 20
post-steps:
  - name: Forward private workflow spans from the host
    if: always()
    continue-on-error: true
    uses: actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3 # v9.0.0
    env:
      NODE_USE_ENV_PROXY: '1'
    with:
      script: |
        const fs = require('fs');
        const path = require('path');
        const { parseOTLPEndpoints, parseOTLPHeaders } = require(path.join(process.env.RUNNER_TEMP, 'gh-aw', 'actions', 'send_otlp_span.cjs'));
        // Diagnostic input only. It cannot supply health decisions or canonical usage.
        // Keep content-bearing spans out of otel.jsonl and uploaded agent artifacts.
        const source = '/tmp/gh-aw/pydantic-ai-private-otel.jsonl';
        if (!fs.existsSync(source)) return;
        const descriptor = fs.openSync(source, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW | fs.constants.O_NONBLOCK);
        try {
          if (!fs.fstatSync(descriptor).isFile()) throw new Error('Workflow telemetry must be a regular file');
          const endpoints = parseOTLPEndpoints();
          for (const line of fs.readFileSync(descriptor, 'utf8').split('\n').filter(Boolean)) {
            let payload;
            try { payload = JSON.parse(line); }
            catch { throw new Error('Invalid workflow span payload'); }
            if (!payload || !Array.isArray(payload.resourceSpans)) throw new Error('Invalid workflow span payload');
            // Preserve SDK-scrubbed private attributes, including long JSON values.
            // gh-aw's infrastructure sender truncates strings and mirrors by default.
            await Promise.all(endpoints.map(async endpoint => {
              let delivered = false;
              for (let attempt = 0; attempt < 3; attempt++) {
                if (attempt) await new Promise(resolve => setTimeout(resolve, 100 * 2 ** (attempt - 1)));
                try {
                  const response = await fetch(endpoint.url.replace(/\/$/, '') + '/v1/traces', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json', ...parseOTLPHeaders(endpoint.headers || '') },
                    body: line,
                    signal: AbortSignal.timeout(120000),
                  });
                  if (response.ok) { delivered = true; break; }
                  if (response.status === 401 || response.status === 403) break;
                } catch {
                  // Report the outcome without logging private payloads or credentials.
                }
              }
              if (!delivered) core.warning('Private workflow telemetry export failed for a configured collector');
            }));
          }
        } finally {
          fs.closeSync(descriptor);
          fs.unlinkSync(source);
        }
safe-outputs:
  threat-detection:
    # gh-aw runs detection only on its Copilot, Claude, and Codex engines. These post-steps run an
    # OpenCode detector in the engine's place, under the step id gh-aw's conclusion step reads.
    engine: false
    post-steps:
      - name: Check out the OpenCode threat detector
        id: detector_checkout
        if: always() && steps.detection_guard.outputs.run_detection == 'true'
        continue-on-error: true
        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          # On a pull request event, the workflow's own commit is the PR's merge commit.
          ref: ${{ github.event.repository.default_branch }}
          path: .gh-aw-detector
          sparse-checkout: |
            .github/actions/setup-douwebot-tools
            .github/scripts
          persist-credentials: false
      - name: Select tool cache key
        id: tools-key
        if: always() && steps.detector_checkout.outcome == 'success'
        continue-on-error: true
        shell: bash
        run: |
          echo "image=${ImageOS}-${ImageVersion}" >> "$GITHUB_OUTPUT"
          echo "python=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')" >> "$GITHUB_OUTPUT"
      # A pull request run searches its own `refs/pull/<number>/merge` cache scope first, and the PR's
      # own `CI` run can write there. These tools run beside provider keys, so restore only on `main`,
      # whose scope only `main` runs write.
      - name: Restore fallback tools
        id: tools-restore
        if: always() && steps.detector_checkout.outcome == 'success' && github.ref == 'refs/heads/main'
        continue-on-error: true
        uses: actions/cache/restore@55cc8345863c7cc4c66a329aec7e433d2d1c52a9 # v6.1.0
        with:
          path: ${{ runner.temp }}/douwebot-tools
          key: douwebot-tools-${{ runner.os }}-${{ runner.arch }}-${{ steps.tools-key.outputs.image }}-${{ steps.tools-key.outputs.python }}-${{ hashFiles('.gh-aw-detector/.github/actions/setup-douwebot-tools/action.yml', '.gh-aw-detector/.github/actions/setup-douwebot-tools/package-lock.json', '.gh-aw-detector/.github/scripts/requirements.txt') }}
      - name: Set up OpenCode
        id: detector_tools
        if: always() && steps.detector_checkout.outcome == 'success'
        continue-on-error: true
        uses: ./.gh-aw-detector/.github/actions/setup-douwebot-tools
        with:
          cache-hit: ${{ steps.tools-restore.outputs.cache-hit }}
          # A chain that names a Mistral link runs it on Mistral's Vibe CLI.
          vibe: ${{ contains(vars.PR_REVIEW_MODEL_CHAIN, '"mistral/') }}
      # A missing verdict concludes as a warning. Stop before the 20-minute job limit so it can.
      - name: Run OpenCode threat detection
        id: detection_agentic_execution
        if: always() && steps.detection_setup.outputs.ready == 'true' && steps.threat_detect_install.outcome == 'success' && steps.detector_tools.outcome == 'success'
        continue-on-error: true
        timeout-minutes: 15
        env:
          OPENCODE_API_KEY: ${{ secrets.OPENCODE_API_KEY }}
          OPENCODE_API_KEY_2: ${{ secrets.OPENCODE_API_KEY_2 }}
          REFUSELESS_API_KEY: ${{ secrets.REFUSELESS_API_KEY }}
          MISTRAL_API_KEY: ${{ secrets.MISTRAL_API_KEY }}
          MISTRAL_API_KEY_2: ${{ secrets.MISTRAL_API_KEY_2 }}
          PR_REVIEW_MODEL_CHAIN: ${{ vars.PR_REVIEW_MODEL_CHAIN }}
          LOGFIRE_TOKEN: ${{ secrets.LOGFIRE_TOKEN }}
          LOGFIRE_URL: ${{ vars.LOGFIRE_URL }}
          PYTHONPATH: ${{ runner.temp }}/douwebot-tools/python
          # Detection only reads, so a failed CLI run is retried. An invalid verdict is not.
          GH_AW_HARNESS_MAX_RETRIES: "3"
        run: |
          export PATH="$RUNNER_TEMP/douwebot-tools/bin:$RUNNER_TEMP/douwebot-tools/opencode/node_modules/.bin:$PATH"
          python3 .gh-aw-detector/.github/scripts/gh_aw_opencode_detect.py
      - name: Report detector usage and outcome
        if: always() && steps.detection_guard.outputs.run_detection == 'true'
        continue-on-error: true
        uses: actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3 # v9.0.0
        env:
          DETECTOR_OUTCOME: ${{ steps.detection_agentic_execution.outcome }}
          DETECTOR_JOB_STATUS: ${{ job.status }}
          # The provider and plan of the last run, which served detection or failed it.
          DETECTOR_PROVIDER: ${{ steps.detection_agentic_execution.outputs.provider }}
          DETECTOR_PLAN: ${{ steps.detection_agentic_execution.outputs.plan }}
          OTEL_SERVICE_NAME: gh-aw.threat-detection
        with:
          script: |
            const fs = require('fs');
            const path = require('path');
            const { logSpan } = require(path.join(process.env.RUNNER_TEMP, 'gh-aw', 'actions', 'otlp.cjs'));
            const directory = '/tmp/gh-aw/threat-detection';
            const read = name => fs.existsSync(name) ? fs.readFileSync(name, 'utf8') : '';
            const log = read(path.join(directory, 'detection.log'));
            // One stream per attempt. Read only step counters: the streams' text is model-authored.
            const streams = fs.readdirSync(process.env.RUNNER_TEMP).filter(name => /^gh-aw-opencode-detector-\d+\.ndjson$/.test(name));
            // A killed run can leave an unterminated last line; every complete event ends in a newline.
            const steps = streams.flatMap(name => read(path.join(process.env.RUNNER_TEMP, name)).split('\n').slice(0, -1))
              .filter(line => line.includes('"step_finish"')).map(line => JSON.parse(line))
              .filter(event => event.type === 'step_finish').map(event => event.part);
            // `gh_aw_opencode_detect.py` also totals OpenCode + Vibe attempts into this summary file (Vibe writes no
            // `step_finish` events to its stream). Fall back to `steps` if the process died before writing it.
            const summaryText = read(path.join(process.env.RUNNER_TEMP, 'gh-aw-opencode-detector-usage.json'));
            const summary = summaryText ? JSON.parse(summaryText) : null;
            const marker = log.match(/THREAT_DETECTION_STATUS: reason=(\w+) exit=(\d+)/);
            const verdictText = read(path.join(directory, 'detection_result.json'));
            const verdict = verdictText ? JSON.parse(verdictText) : null;
            const outcome = process.env.DETECTOR_JOB_STATUS === 'cancelled' ? 'cancelled' : process.env.DETECTOR_OUTCOME || 'unknown';
            const valid = verdict && ['prompt_injection', 'secret_leak', 'malicious_patch'].every(key => typeof verdict[key] === 'boolean');
            const failed = outcome !== 'success' || !valid;
            const sum = value => steps.reduce((total, step) => total + value(step), 0);
            const requests = summary ? summary.requests : steps.length;
            const attributes = {
              'gh-aw.telemetry.source': 'detector-evidence',
              'gh-aw.detector.outcome': outcome,
              'gh-aw.detector.reason': marker ? marker[1] : valid ? 'verdict' : 'missing_verdict',
              'gh-aw.detector.verdict': valid ? verdict.prompt_injection || verdict.secret_leak || verdict.malicious_patch ? 'blocked' : 'clean' : 'missing',
              'gh-aw.detector.provider': process.env.DETECTOR_PROVIDER || 'unknown',
              'gh-aw.detector.plan': process.env.DETECTOR_PLAN || 'unknown',
              'gh-aw.detector.attempts': summary ? summary.attempts : streams.length,
              'gh-aw.detector.requests': requests,
              'gh-aw.detector.usage_available': requests > 0,
              'gh-aw.detector.usage.input_tokens': summary ? summary.input_tokens : sum(step => step.tokens?.input ?? 0),
              'gh-aw.detector.usage.output_tokens': summary ? summary.output_tokens : sum(step => step.tokens?.output ?? 0),
              'gh-aw.detector.usage.reasoning_tokens': summary ? summary.reasoning_tokens : sum(step => step.tokens?.reasoning ?? 0),
              'gh-aw.detector.usage.cache_read_tokens': summary ? summary.cache_read_tokens : sum(step => step.tokens?.cache?.read ?? 0),
              'gh-aw.detector.usage.cache_write_tokens': summary ? summary.cache_write_tokens : sum(step => step.tokens?.cache?.write ?? 0),
              'gh-aw.detector.cost': sum(step => step.cost ?? 0),
              'gh-aw.detector.log_available': Boolean(log),
            };
            await logSpan('gh-aw.detector.result', attributes, {
              startMs: Number(process.env.GITHUB_AW_OTEL_JOB_START_MS) || Date.now(),
              isError: failed,
              errorMessage: failed ? attributes['gh-aw.detector.reason'] : undefined,
            });
---

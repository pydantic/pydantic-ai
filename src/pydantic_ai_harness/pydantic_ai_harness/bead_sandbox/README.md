# Bead Sandbox

Run an agent's commands and file edits in an isolated [bead](https://bead.run) cloud sandbox.

BeadSandbox and BeadSandboxBackend use bead's E2B-compatible sandbox API and the BEAD_API_KEY environment variable. They retain the workspace, continuation, timeout, file and command behavior of the E2B sandbox while giving refs the bead provider identity.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/bead_sandbox/)

See the Bead Sandbox guide at https://ai.pydantic.dev/harness/bead-sandbox/.

## Telemetry

This capability uses the Harness's existing workspace instrumentation. Agent run spans record the workspace provider and ID, and individual tool calls record the commands and file operations they perform.

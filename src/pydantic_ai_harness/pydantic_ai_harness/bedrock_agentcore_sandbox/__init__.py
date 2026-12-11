"""AgentCore sandbox capability: gives agents an isolated AWS-hosted computer to work in.

`BedrockAgentCoreSandbox` is the supported entry point; build an agent with it and add tools that use the
workspace, such as `Coder`. `BedrockAgentCoreSandboxBackend` is the Amazon Bedrock AgentCore Code
Interpreter implementation of Pydantic AI's workspace backend protocol, public for applications
that want to start or attach to a session themselves and pass it to a run as `workspace=`.
"""

from pydantic_ai_harness.bedrock_agentcore_sandbox._backend import BedrockAgentCoreSandboxBackend
from pydantic_ai_harness.bedrock_agentcore_sandbox._capability import BedrockAgentCoreSandbox

__all__ = [
    'BedrockAgentCoreSandbox',
    'BedrockAgentCoreSandboxBackend',
]

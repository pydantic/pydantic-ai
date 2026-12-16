FROM python:3.13-slim

# Dependencies only: the repo is mounted at /src by docker-compose.yml, so the sandbox runs the branch under test.
RUN pip install --no-cache-dir pydantic-ai-slim 'pydantic-monty>=1.7.0,<2' genai-prices httpx2

ENV PYTHONPATH=/src/pydantic_ai_slim:/src/pydantic_graph:/src/src/pydantic_ai_harness
WORKDIR /sandbox

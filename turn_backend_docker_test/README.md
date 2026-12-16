# Docker sandbox for `CodeMode(monty_sandbox=TurnBackend)`

Runs every `CodeMode` turn of an agent on a server that stays up in a container, through a `TurnBackend`. Not part of the PR: delete it before pushing.

```bash
docker compose -f turn_backend_docker_test/docker-compose.yml up -d --build --wait
uv run --no-sync python -m turn_backend_docker_test.check   # scripted model, no credentials
uv run --no-sync pax --agent turn_backend_docker_test.agent:agent   # same agent in Pax, needs ANTHROPIC_API_KEY
docker compose -f turn_backend_docker_test/docker-compose.yml down
```

- `server.py` runs in the container with a warm Monty pool. `POST /turn` takes a `TurnRequest` as JSON and returns a `MontyTurn`.
- `backend.py` is the `TurnBackend`: it posts each turn to `http://127.0.0.1:18765`.
- The container mounts the repo read-only at `/src` and runs the branch's `pydantic_ai_harness`. `check.py` asserts that the five turns ran in the container (the server's `X-Sandbox-Host` header) and not on the host.
- The agent writes only through `./workspace`, mounted read-write as `/work` for snippets. The rest of the container is read-only.

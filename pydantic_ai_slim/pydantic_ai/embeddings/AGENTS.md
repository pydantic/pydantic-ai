# Embeddings

When you review a pull request that changes this directory, apply "This check" in [Provider Adapters](../../../agent_docs/provider-adapters.md). Its "Embeddings" section covers this directory.

- Call `prepare_embed` first in an `EmbeddingModel` subclass, and raise provider errors as the model error categories (https://github.com/pydantic/pydantic-ai/pull/10804).
- The `Supported by:` lists in `settings.py` are maintained by hand: compare them with the adapters by reading.

# Image generation

When you review a pull request that changes this directory, apply "This check" in [Provider Adapters](../../../agent_docs/provider-adapters.md). Its "Image generation" section covers this directory.

- List an image-only model in `KnownImageGenerationModelName`, not in `KnownModelName`. It has no `ModelProfile`.
- When you change a size or aspect-ratio table in `_<provider>_geometry.py`, verify it against the provider's documentation, or probe each combination where the provider publishes no exact shapes, and update the support matrix in `docs/image-generation.md`.

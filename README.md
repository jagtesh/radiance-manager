# radman

Radiance, served: upstream Radiance's engine as it is released, plus the few things it lacks.

| Layer | Where | What |
|---|---|---|
| Engine | `upstream/` (git submodule, a release tag) | upstream Radiance, never edited here |
| Patches | `patches/` (`series` lists them in order) | what neither a plugin nor the gateway can do; each is tagged *candidate* (offered upstream) or *carry* |
| Plugins | `plugins/` | kernel library and architectures built out of tree against the engine |
| Gateway | `gateway/` | keys, route presets, LoRA profiles, MCP, LiteLLM, logs; speaks only the engine's public HTTP API |
| Configuration | `conf/` | `radiance.yaml` (the engine's); `gateway.yaml` (settings, models, routes) and `loras.yaml` (LoRA profiles), the gateway's |

Models are outside the repository, in `/path/to/models`.

```
scripts/build-engine     upstream at the submodule's commit + patches/series -> build/engine
```

The design, what was given up and the phases: [docs/PLAN.md](docs/PLAN.md). Decisions and
measurements since: [docs/DECISIONS.md](docs/DECISIONS.md).

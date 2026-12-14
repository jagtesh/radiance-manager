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

The design and phases are in [docs/PLAN.md](docs/PLAN.md). See [docs/DECISIONS.md](docs/DECISIONS.md)
for project decisions. [Image edits](docs/IMAGE-EDITS.md) covers Qwen and Ideogram sizing,
mirrored borders and the Ideogram restore regression.

Benchmark results, comparison images and the spike report live in the optional
[docs/results](docs/results) submodule. Initialize the engine for builds, and fetch
the artifacts when you need the measurements.

```sh
git submodule update --init upstream
git -c protocol.file.allow=always submodule update --init docs/results
```

The artifact repository is hosted locally at `/path/to/radman-artifacts.git`. Its
`radman-source/<original-commit>` tags locate the archived portion of each
original Radman commit that touched the results or spike report.

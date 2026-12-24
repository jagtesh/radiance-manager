# radiance-manager

radiance-manager (radman) serves many models from one [Radiance](https://codeberg.org/StillDeadcode/radiance)
engine: the engine as it is released, plus a gateway, plugins and a short patch series for what it lacks.

| Layer | Where | What |
|---|---|---|
| Engine | `upstream/` (git submodule, a release tag) | upstream Radiance, never edited here |
| Patches | `patches/` (`series` lists them in order) | what neither a plugin nor the gateway can do; each is tagged *candidate* (to be offered upstream) or *carry* |
| Plugins | `plugins/` | kernel library and architectures built out of tree against the engine |
| Gateway | `gateway/` | keys, route presets, LoRA profiles, MCP, LiteLLM, logs; speaks only the engine's public HTTP API |
| Configuration | `conf/examples/` | `radiance.yaml` (the engine's); `gateway.yaml` (settings, models, routes) and `loras.yaml` (LoRA profiles), the gateway's |

## Build

You need ROCm with `hipcc`, CMake, Ninja, ccache and Rust. `ROCM_BIN` names ROCm's `bin` directory.

```sh
git clone --recurse-submodules https://github.com/jagtesh/radiance-manager.git
cd radiance-manager
ROCM_BIN=/opt/rocm/bin scripts/build-engine    # upstream + patches/series -> build/engine, then the plugins
cd gateway
CARGO_TARGET_DIR=../build/gateway-target cargo build --release --locked
```

## Configure and run

```sh
cp conf/examples/*.yaml conf/                  # then set your own models and paths
mkdir -p runtime
(umask 077; openssl rand -hex 32 > runtime/api-keys)
build/gateway-target/release/radman-gateway --config conf/gateway.yaml --check
build/gateway-target/release/radman-gateway --config conf/gateway.yaml
```

`conf/*.yaml`, `runtime/` and `build/` are not tracked. Keep models outside the repository.
[gateway/README.md](gateway/README.md) describes the gateway, and
[deploy/radman.service](deploy/radman.service) is an example systemd unit.

## License

BSD 3-Clause, Copyright (c) 2026, Jagtesh Chadha: see [LICENSE](LICENSE). `patches/` and
`plugins/libradium/` derive from Radiance and stay under Apache-2.0; [NOTICE](NOTICE) has the
details. The `upstream/` submodule is under its own license.

# radman-gateway

The process clients talk to. It sits in front of one upstream Radiance engine (`radiance --config
conf/radiance.yaml`) and adds what the engine does not have: API keys, the route IDs, LoRA
profiles, `/v1/models` names and capabilities, MCP, LiteLLM discovery, logs and metrics. It
supervises the engine: it starts it, restarts it when it exits, stops it with SIGTERM, and holds
requests while the engine does not answer `/health`.

The gateway reaches the engine only through its public HTTP routes (the OpenAI routes, `/health`,
`/v1/models`) and `/admin/fleet`. It has no view of models, memory or GPUs beyond what those return.

It was made from radiance-manager (an earlier project), with the per-model workers, the
memory arbitration, the KV saves and the worker protocol taken out.

## Layout

    gateway/
      Cargo.toml, Cargo.lock      workspace: this crate and mcp/
      src/main.rs                 arguments, signals (HUP reload, TERM/INT stop)
      src/config.rs               gateway.yaml
      src/yaml.rs                 the strict YAML reader (both files)
      src/engine.rs               the engine process: start, health, restart, stop, the request hold
      src/gateway.rs              shared state, reload
      src/server.rs               listener, auth, gateway routes, request rewriting, the proxy
      src/routing.rs              route resolution, presets, multipart editing, refused paths
      src/images.rs               radium's image fields: mode translated, variations/stages refused
      src/routes.rs               gateway.yaml `routes:`
      src/loras.rs                loras.yaml and the profile expansion
      src/listing.rs              /v1/models
      src/litellm.rs              LiteLLM /model/info and MCP REST
      src/mcp.rs                  /mcp, hosted in process (the mcp/ crate does the protocol)
      src/metrics.rs, logs.rs     /metrics, the log ring and /logs
      src/bin/fake_engine.rs      a stand-in engine for the tests (no GPU)
      tests/router_ported.rs      end-to-end tests against the fake engine
      mcp/                        the MCP image tools

Its settings are in `conf/` (copy them from `conf/examples/`; `conf/*.yaml` is not tracked): `gateway.yaml` (the settings, `engine:`, `mcp:`, `models:` and
`routes:`) and `loras.yaml` (the LoRA profiles). API keys are in `runtime/api-keys`, one per line,
never in git. Relative paths are read from the file's directory.

Both files are read strictly (serde_norway, YAML 1.2): an unknown key, a key twice (a route ID, a
model, a field), or a value of the wrong type refuses the file with its name, the key's place and
the line, and `--check` and the start exit non-zero; a reload keeps the old settings. A string key
takes a string only: quote a value YAML reads as a number, a boolean or null (`"1.0"`, `"true"`,
`"~"`), as the files do for addresses, URLs and `name:value` pairs. `on`, `no` and `0600` are
strings in YAML 1.2. A boolean takes `true` or `false` only.

## Build and test

    cd gateway
    CARGO_TARGET_DIR=../build/gateway-target ~/.cargo/bin/cargo build --release --locked
    CARGO_TARGET_DIR=../build/gateway-target ~/.cargo/bin/cargo test --workspace --locked

The tests start the gateway and the fake engine on loopback ports between 23000 and 31000.

## Running

    radman-gateway [--config conf/gateway.yaml] [--check] [--print-config]

`--check` loads every file the settings name and says whether the engine binary and its YAML exist.
`--print-config` prints the resolved settings and counts the keys without showing them.

With `engine: supervise: true` the gateway runs `BINARY --config CONFIG` (and `RADIANCE_HOME`
when `radiance-home` is set) as its child. The engine must listen on `engine: url`, which must be
loopback. With `supervise: false` someone else runs the engine and the gateway only follows its
`/health`.

## HTTPS

Add this block to `conf/gateway.yaml` to serve HTTPS alongside HTTP.

```yaml
tls:
  listen: "0.0.0.0:8443"  # default when tls is configured
  cert: ../runtime/tls/fullchain.pem
  key: ../runtime/tls/privkey.pem
```

Use a PEM chain with the server certificate first and a matching unencrypted PEM private
key readable only by the gateway account. Paths are relative to the YAML file. Run
`radman-gateway --check` before restarting. Adding, removing or moving a listener requires
a gateway restart. After renewing the files, use `systemctl reload radman` to apply them to
new connections. A failed reload keeps the previous pair.

Both listeners use the same routes, API keys and connection limit. The TLS handshake has
the same timeout as reading HTTP headers (`client-header-timeout-s`). HTTP remains available
without redirection. Set the top-level `listen` to `127.0.0.1:8000` to restrict HTTP to local
clients. For HTTPS links and browser access through MCP, set `mcp.public-url` to the
client-facing origin such as `https://radman.example.org:8443`. The engine stays on loopback HTTP.

The HTTPS integration test uses `openssl` and `curl` to create and verify temporary certificates.

## Routes

Public (with a key, unless `keys-file` is empty):

- Every OpenAI route the engine serves, proxied. A POST with a JSON body or a multipart form that
  names a `model` is rewritten first (below). Streaming replies pass through as they arrive; a
  client that disconnects closes the engine's connection, which cancels the request there.
- `GET /v1/models`, `/v1/models/{id}`: the gateway's listing (below).
- `GET /model/info`, `/v1/model/info`, `/v1/mcp/server`, `/mcp-rest/tools/*`: LiteLLM.
- `/mcp`: MCP over HTTP (its own Origin check against `mcp: public-url`).
- `GET /running` (the loaded models, from `/admin/fleet`), `/manager/status`, `/metrics`, `/logs`,
  `/logs/stream[/SOURCE]`.
- `/upstream/{anything}/{path}`: `path` to the engine, unchanged.
- `/health`: the gateway's own, always `OK`.

When a client such as Cherry Studio sends Radman's image tool descriptions with
`/v1/chat/completions`, the gateway adds an `attach_` reference beside each inline
PNG, JPEG or WebP in user messages. The model can pass these references directly in
the `image` argument of `edit_image` or `generate_image`, including an ordered list.
Chat and MCP must go through the same gateway process. Treat references as private.
The gateway caches the inline data in memory for ten minutes after the last chat
submission containing it, evicting older entries above 256 images or 128 MiB.
Restarting the gateway clears this cache.

For a separate file transfer, `upload_image` creates an empty ticket. PUT the original
file bytes to `upload_url` and use the response's `image` field. The ticket URL itself
works after a successful PUT until the ticket expires. An empty ticket is rejected
before job creation, so the caller can complete the PUT and retry the same request ID.

Refused with 403 in every spelling (encoded, doubled slashes, dot segments, any case): `/admin/*`,
`/diagnostics`, `/reset_prefix_cache`, `/sessions`, `/load_lora_adapter`, `/unload_lora_adapter`,
with or without `/v1`. Through the gateway every caller would reach the engine as its operator.

Loopback only, no key: `POST /manager/reload` (gateway.yaml with its routes, and loras.yaml; then SIGHUP to
the engine, which re-reads its YAML), `/manager/restart`, `/manager/stop` (holds the engine down),
`/manager/start`.

Unloading and parking, loopback only, no key (with `admin-loopback-only: false`, a key from
elsewhere), through the engine's fleet admin `POST /admin/models/NAME/unload|park` (upstream
docs/MULTIMODEL.md):

- radium's `/unload` and `/api/models/unload` (any method): every model `/admin/fleet` shows loaded
  or parked; `/api/models/unload/ID`: one. Radium took these with a key from the LAN; now they are
  operator routes, refused from elsewhere with 403 "unloading models is loopback only".
- `POST /manager/unload`, `/manager/unload/ID`, `/manager/park/ID`.

ID may be a route (it stands for its model: `textgen-tools` is textgen). The answer is radium's
`{"msg": "ok", "stopped": [...]}` (`"parked"` for a park) with each model's `results` and `failed`;
for one ID, the engine's refusal passes on with its status (404 unknown, 409 pinned or busy).

## Request rewriting

1. The ID: a route of gateway.yaml's `routes:` applies its `set` and `defaults` and names its model; any
   other ID goes to the engine as it is. The reply carries `x-radiance-model`. A route with
   `refuse: ...` is answered 501 with that message (krea2-dual). A route, or a model
   gateway.yaml names, whose model the engine does not list is answered 404 "ID: model 'NAME' is not served yet
   (the engine does not list it)" instead of the engine's refusal. That check starts once the
   engine has listed its models, and the list is read again before refusing.
2. Radium's image fields (`src/images.rs`), on `/v1/images/*`, after the route's fields:
   - A model's `default-image-size` applies when `size`, `width` and `height` are all absent.
     Generators use 768×768. Explicit `size: "auto"` keeps the engine's automatic sizing.
     A route with `set.size` removes competing dimensions, so `-mid` always gives 1024×1024
     and `-hi` gives 1536×1536. Fixed-scale upscalers have no default canvas.
   - For the experimental `upscale-1.25x` preset, send one image up to 1 MP to
     `/v1/images/edits`. It selects `esrgan-4x` with `size: "1.25x"` (engine patch 0087).
     The engine blends the full 4× output, then uses alpha-aware Lanczos3 before encoding.
     Each original side grows by 25%, rounded to the nearest pixel with ties up.
     For example, 768×1024 becomes 960×1280. Use PNG for lossless output (the default).
     Plain `esrgan-4x` still returns 4× at its default size.
   - `mode = "generate"`: removed; the request goes to `/v1/images/generations` unless it carries
     pictures (upstream reads references on its edits route only).
   - `mode = "identity_edit"`: removed; the request goes to `/v1/images/edits`, its default stack
     is the model's `edit-lora-profile` (and optional `edit-lora` if configured is put first in
     `loras`, any other mention of it taken out); `ref_boost` is the model's `edit-ref-boost` (2
     for krea2) unless the client sent one. A model without `edit-lora` or `edit-lora-profile`: 400.
     With `edit-lora` set and `lora` or a `<lora:...>` tag instead of `loras`: 400. This is the
     engine's grounded krea2 edit (patches 0028, 0029); `krea2-edit` is listed. In MCP,
     `krea2-edit` is the only Krea 2 route offered for `edit_image` and reference-guided
     `generate_image`, while `krea2-default`, `krea2`, and `krea2-*` generation presets are
     text-to-image only.
   - `mode = "enhance"`, on a model with `enhance: true` (kroma, kroma-031; any other: 400):
     removed; the request goes to `/v1/images/edits` (one picture) with `strength` 0.25 (radium's
     Kroma enhancement denoise) and `num_inference_steps` four times the request's steps (`steps`,
     else `num_inference_steps`, else the model's `enhance-steps`, 12), because the engine keeps the
     last floor(steps x strength) steps: the client's count is the last quarter, as radium's
     schedule was. At most 50 steps (the engine's 200). A client that sends its own `strength`
     keeps its steps as sent (renamed as below).
   - any other `mode`: 400.
   - `variations`, `branch_at_percent`, `stages`: 400 "`variations` is not served: the new engine
     (upstream Radiance) has no shared-denoising variations..." (and likewise). Their neutral values
     (`variations: 1`, `stages: []`, null) are dropped.
   - `reference_position` and every other field pass on; the engine judges them.
3. The LoRA profile (image routes): `lora_profile` from the request or the route becomes `loras`.
4. On `/v1/images/*`, the old `steps` is renamed `num_inference_steps` (unless enhance already
   wrote it: one field, written once).

A form (multipart) gets the same, its fields read as JSON where they parse (`variations=1`), `loras`
written as JSON text.

The MCP tools' quality "high" sends the call to the model's `high-quality` model (krea2 to
krea2-hq), keeping the route's fields. An HTTP body's `quality` is passed on unchanged.

## LoRA profiles

`loras.yaml` has one entry a model: `loras` names its LoRA files, optional `base` lists adapters
always merged into every profile (sent with `"base": true` so the engine fuses them once and
reuses them across profiles), and `profiles` lists each stack's strengths (`{}` keeps only
`base`, or no LoRA when `base` is absent). A profile naming a `base` key overrides its strength.
The engine finds a LoRA by name in its `lora-dir`, as the file's path under that directory without
`.safetensors`. So the gateway turns

    krea2:
      loras:
        detail: example_detail_v1.0.safetensors
        aster: example-aster.safetensors
      base:
        detail: 1.0
      profiles:
        aster:
          aster: 0.8

and `{"model": "krea2", "lora_profile": "aster"}` into

    {"model": "krea2", "loras": [{"name": "example_detail_v1.0", "weight": 1.0, "base": true},
                                 {"name": "example-aster", "weight": 0.8}]}

In a multipart form, `loras` is a field holding that array as JSON text, which the engine reads the
same way. The rules, as the old engine had them:

- A request naming `loras`, `lora` or a `<lora:...>` prompt tag gets no profile. Naming a profile as
  well is a 400.
- A request naming neither gets its model's `lora-profile` (gateway.yaml), an identity edit its
  `edit-lora-profile`. An empty profile sends no `loras`.
- A route's `defaults: {lora_profile: ...}` gives way to explicit LoRAs. A `set` profile does not.
- `lora-section` lets a model use another model's entry (krea2-hq uses krea2's).
- `lora-dir` must be the engine's `lora-dir`. Every file must be inside it, and names must pass the
  engine's name check. Limits are the engine's: at most 16 LoRAs, strengths within [-16, 16].

## /v1/models

The engine's cards, in its order, refreshed on each request while the engine is ready. Before the
engine has ever answered, the list is the `models:` names of gateway.yaml. On each card:

- `name`, `description` and `capabilities {in, out}` (plus `architecture`) come from gateway.yaml.
- `reasoning-efforts` on a model sets `reasoning_efforts` on its cards and
  `supported_reasoning_efforts` on its LiteLLM entries. Both report the first level as
  `default_reasoning_effort`. Omit the list for models without an advertised set.
  Keep the engine's defaults and template in sync with these fields.
- `state` is the engine's (cold, loading, resident, parked, ...).
- `context_length` is the engine's `max_model_len`. The engine reports it only while the model is
  loaded, so the last value seen is kept in `model-meta-file`.
- The engine's `root` (a local path) is left out.
- `listed: false` models are hidden.
- A raw id a route sends with `set.model` (a text LoRA, `textgen:textgen-tools`) is
  listed only as the route's id (textgen-tools), which is listed while the engine serves both
  its model and that id. A request naming the raw id still passes.

The routes follow, each listed while the engine serves its model. They carry `parent`, and the
model's capabilities.

## Not implemented

- WebSocket upgrades. Needed only if an audio model is served.

## TODO

- Enhance is reachable over HTTP only: kroma's capabilities-in is text, so the MCP tools'
  edit_image does not offer it, and they have no `mode` argument.
- Per-model queue limits and 429s are the engine's now. The gateway has only `max-connections` and
  the hold.

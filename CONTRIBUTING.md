# Contributing

## Commit messages

Use `scope: summary` for every commit subject (imperative, lowercase after the colon), for example:

- `neutrino2: add native FV51, Fermion-KV, EAGLE-3 v2 and LoRA plugin`
- `docs: use lowercase repository name`
- `gateway: add request timeout handling`

## Public repository hygiene

- Never commit local environment paths, hostnames, LAN IP addresses, API keys, or private model/LoRA names.
- Keep machine-specific configuration in gitignored files (`conf/radiance.yaml`, `conf/gateway.yaml`, `runtime/`).
- Scripts should take paths and model/adapter locations via CLI arguments or environment variables rather than hardcoded defaults.
- Never edit or commit inside `upstream/`; engine changes belong in `patches/` (listed in `patches/series`) and only when a plugin or the gateway cannot handle them.

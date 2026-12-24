# Agent instructions for radman

- `upstream/` is a submodule at an upstream release. Never edit or commit in it. A change to the
  engine is a file in `patches/`, listed in `patches/series`, made with `git format-patch` from
  `build/src` (the worktree `scripts/build-engine` applies the series in).
- Before adding a patch, show that a plugin (`plugins/`) or the gateway cannot do it. Tag each
  patch in its message: `Radman: candidate` (to be offered upstream) or `Radman: carry`.
- The gateway uses only the engine's public HTTP routes. No private contract, no shared memory,
  no second arbiter: the engine's fleet owns memory.
- One engine process serves every model. Do not start a process per model.
- Model weights and adapters live outside this repository; never track them here.
- Builds: `scripts/build-engine` for the main tree; every other ninja run goes through
  `scripts/build-tree DIR [targets]`, which queues on one build lock so builds never run side by
  side. In a work tree build only the targets you changed (`radiance`, one plugin, one test), never
  the whole tree: a GPU kernel file takes 12-27 minutes to compile. Take kernel libraries and
  untouched plugins from the main tree's `build/engine/radiance_home`. Avoid git operations that
  re-stamp many files in a work tree (rebase, checkout); commit on top instead.
- The card has its own lock, `/tmp/radiance-gpu-experiments.lock`: hold it for as long as an engine
  of yours runs, and never while compiling. Timings need an idle card and an idle CPU.
- Commits: every commit subject must follow `scope: summary` (e.g. `neutrino2: add native FV51
  plugin`, `docs: use lowercase repository name`). Keep public `main` commits free of local
  environment paths, hostnames/IPs, and private model or LoRA names. See `CONTRIBUTING.md`.

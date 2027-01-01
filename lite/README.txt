Gradio Lite proof of concept
============================

Build and serve locally:

  python lite/build.py --serve

Open:

  http://127.0.0.1:8765/poc.html   Short OceanSwim run and IndexedDB cache check
  http://127.0.0.1:8765/index.html  Shared full application UI

The full native app remains available with:

  python app.py

The build embeds the shared Python source files, pins Gradio Lite 5.45.0, and
filters selected PyPI indexes through a service worker to avoid incompatible
new releases of Gradio's dependencies. The generated site is ignored by git.
Browser cache data is stored in IndexedDB per origin and is not shared between
users. Lite evaluation shows only available precomputed runs, defaults to that
count, and cannot start new evaluation runs. Big Maze is unavailable in Lite;
native Gradio still supports it and continues to use the SQLite cache.
Lite training shows a visible timestep counter every five steps and refreshes
charts every ten steps by default (or at each completed episode).

Precompute named defaults:

  python -m evaluation.precompute --runs 2 --workers 4

Add --workers 4 to run independent task/model/run jobs in parallel (default: 1).
Choose fewer workers for pooled comparisons. Workers retain
the same run seeds and write through one parent process; existing results are
reused. Each completed job prints progress to stderr.
CPU time is recorded per model and phase and accumulated across runs. Use
--refresh-timings to rerun selected jobs whose timings are missing; ordinary
precompute reuses existing results. Published timings come from the generating
machine, not from the visitor's browser.

The output is lite/precomputed.json. It is embedded in the static site and
served as a read-only baseline; browser-local results remain separate. By
default, all evaluation methods and all named tasks except Big Maze are included.
Big Maze remains available for live evaluation but is excluded from precomputation
by default and by --tasks all. Use --tasks or --models to restrict coverage, and
omit --runs to use the normal preset run count (16). The initial published baseline
started with two runs per task and method. The expanded baseline uses 16 runs for
RiverSwim, Big RiverSwim and OceanSwim, 8 for Big OceanSwim, and 4 for Dearden
Maze and its Strens replication. To reproduce those targets:

  python -m evaluation.precompute --tasks riverswim,riverswim_big,oceanswim --runs 16 --workers 4
  python -m evaluation.precompute --tasks oceanswim_big --runs 8 --workers 4
  python -m evaluation.precompute --tasks dearden,dearden_replication --runs 4 --workers 4

Precompute interactive training checkpoints for Big OceanSwim (10x10):

  python -m ui.training_checkpoints

The default stores tabular and pooled PSRL at step 0 and every 100 steps through
10,000, using the named default settings and fixed-interval resampling with K=1.
The generated lite/training_checkpoints.json contains independently restorable
compressed NumPy snapshots (no pickle); the command reports the file size and
average/maximum compressed bytes per checkpoint. The site embeds this data; it
is only decompressed when a checkpoint is selected. Jump ahead to checkpoint restores the
learned agent and RNGs so training can continue; Hypothesis starts a fresh rollout
from the selected state. For pooled PSRL, rollout sampling does not modify the
restored agent. Completed episode returns, expected returns and durations are
preserved for the performance chart. Use --steps and --interval to generate a
different horizon.
At 10,000 steps the 202 checkpoints occupy about 9.8 MB as JSON (6.8 MB gzip);
each checkpoint averages about 36 KB compressed, including recent chart history.

Run the browser smoke test after building:

  python -m pip install -r lite/requirements-test.txt
  python -m playwright install --with-deps chromium
  python lite/smoke.py

To test a deployed GitHub Pages site:

  python lite/smoke.py --url https://mjstrens.github.io/PSRL/

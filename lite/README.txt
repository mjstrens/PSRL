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
users. Native Gradio continues to use the SQLite cache.

Precompute named defaults:

  python -m evaluation.precompute --tasks riverswim,riverswim_big,oceanswim,oceanswim_big --runs 2

The output is lite/precomputed.json. It is embedded in the static site and
served as a read-only baseline; browser-local results remain separate. Use
--tasks all or --models all to expand coverage, and omit --runs to use the
normal preset run counts. The initial published baseline covers standard and
Big RiverSwim/OceanSwim with two runs of the default comparison models.

Run the browser smoke test after building:

  python -m pip install -r lite/requirements-test.txt
  python -m playwright install --with-deps chromium
  python lite/smoke.py

To test a deployed GitHub Pages site:

  python lite/smoke.py --url https://mjstrens.github.io/PSRL/

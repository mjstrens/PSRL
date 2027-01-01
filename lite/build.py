"""Build static Gradio Lite proof-of-concept pages from the shared source tree."""

import argparse
from html import escape
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.cache import cache_revision
OUTPUT = ROOT / "lite" / "site"
PACKAGES = ("runtime", "algorithms", "environments", "evaluation", "planning", "training", "ui", "visualization")
LITE_VERSION = "5.45.0"
FONT_URL = "https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.2.7/files/ibm-plex-mono-latin-400-normal.woff2"
FONT_LICENSE_URL = "https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.2.7/LICENSE"
PINS = {
    "huggingface-hub": "0.33.5",
    "anyio": "4.8.0",
    "typing-extensions": "4.15.0",
    "fastapi": "0.115.12",
    "starlette": "0.46.2",
}


def source_files():
    yield "requirements.txt", (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for package in PACKAGES:
        for path in sorted((ROOT / package).glob("*.py")):
            yield path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")


def pinned_wheels():
    wheels = {}
    for name, version in PINS.items():
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json") as response:
            data = json.load(response)
        wheel = next(item for item in data["urls"] if item["filename"].endswith(".whl"))
        wheels[name] = (wheel["filename"], wheel["url"])
    return wheels


def service_worker(wheels):
    return f"""const pins = {json.dumps(wheels)};
self.addEventListener("install", event => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));
self.addEventListener("fetch", event => {{
    const url = new URL(event.request.url);
    if (url.hostname !== "pypi.org" || !url.pathname.startsWith("/simple/")) return;
    const name = url.pathname.split("/")[2].replaceAll("_", "-");
    if (!pins[name]) return;
    const [filename, wheel] = pins[name];
    event.respondWith(new Response(
        `<!doctype html><a href="${{wheel}}">${{filename}}</a>`,
        {{headers: {{"Content-Type": "text/html"}}}}
    ));
}});
"""


def build_page(entrypoint: str) -> str:
    files = [
        ("app.py", (ROOT / "lite" / entrypoint).read_text(encoding="utf-8"), True),
        *((name, source, False) for name, source in source_files()),
    ]
    precomputed = ROOT / "lite" / "precomputed.json"
    if precomputed.is_file():
        files.append(("precomputed.json", precomputed.read_text(encoding="utf-8"), False))
    checkpoints = ROOT / "lite" / "training_checkpoints.json"
    if checkpoints.is_file():
        files.append(("training_checkpoints.json", checkpoints.read_text(encoding="utf-8"), False))
    tags = "\n".join(
        f'<gradio-file name="{escape(name, quote=True)}"{" entrypoint" if main else ""}>'
        f"{escape(source, quote=False)}</gradio-file>"
        for name, source, main in files
    )
    requirements = (ROOT / "lite" / "requirements.txt").read_text(encoding="utf-8").strip()
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PSRL – Gradio Lite proof of concept</title>
<script type="module">
if ("serviceWorker" in navigator) {{
    await navigator.serviceWorker.register("./sw.js");
    await navigator.serviceWorker.ready;
    if (!navigator.serviceWorker.controller) {{
        await new Promise(resolve => navigator.serviceWorker.addEventListener("controllerchange", resolve, {{once:true}}));
    }}
}}
await import("https://cdn.jsdelivr.net/npm/@gradio/lite@{LITE_VERSION}/dist/lite.js");
</script>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@gradio/lite@{LITE_VERSION}/dist/lite.css">
<style>
@font-face {{
    font-family: "IBM Plex Mono";
    src: url("./static/fonts/IBMPlexMono/IBMPlexMono-Regular.woff2") format("woff2");
    font-weight: 400;
    font-style: normal;
    font-display: swap;
}}
</style>
</head>
<body>
<gradio-lite>
<gradio-requirements>
{requirements}
</gradio-requirements>
{tags}
</gradio-lite>
</body>
</html>
"""


def build(output: Path = OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    precomputed = ROOT / "lite" / "precomputed.json"
    if precomputed.is_file():
        data = json.loads(precomputed.read_text(encoding="utf-8"))
        if data.get("revision") != cache_revision():
            raise ValueError("Precomputed results are stale; rerun evaluation.precompute.")
    for stale in ("gradio-5.45.0-cp312-none-any.whl", "gradio_client-1.13.0-py3-none-any.whl",
                  ".wheel-patch-version"):
        (output / stale).unlink(missing_ok=True)
    (output / "sw.js").write_text(service_worker(pinned_wheels()), encoding="utf-8")
    font = output / "static" / "fonts" / "IBMPlexMono"
    font.mkdir(parents=True, exist_ok=True)
    for filename, url in (("IBMPlexMono-Regular.woff2", FONT_URL), ("LICENSE.txt", FONT_LICENSE_URL)):
        destination = font / filename
        if not destination.exists():
            with urllib.request.urlopen(url) as response:
                destination.write_bytes(response.read())
    (output / "index.html").write_text(build_page("entrypoint.py"), encoding="utf-8")
    (output / "poc.html").write_text(build_page("poc.py"), encoding="utf-8")
    if precomputed.is_file():
        (output / "precomputed.json").write_bytes(precomputed.read_bytes())
    checkpoints = ROOT / "lite" / "training_checkpoints.json"
    if checkpoints.is_file():
        (output / "training_checkpoints.json").write_bytes(checkpoints.read_bytes())
    return output


def serve(port: int):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(OUTPUT), **kwargs)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Gradio Lite proof of concept: http://127.0.0.1:{port}/poc.html", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    build()
    if args.serve:
        serve(args.port)

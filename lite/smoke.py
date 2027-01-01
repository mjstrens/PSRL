"""Browser smoke test for the generated Gradio Lite site."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from threading import Thread

from playwright.sync_api import expect, sync_playwright


SITE = Path(__file__).resolve().parent / "site"


def smoke(url: str):
    base = url.rstrip("/") + "/"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context()
        page = context.new_page()
        page.on("pageerror", lambda error: print("Browser error:", error))
        page.on("console", lambda message: print(message.text) if message.type == "error"
                and ("Traceback" in message.text or "ModuleNotFoundError" in message.text) else None)
        page.goto(base + "poc.html", wait_until="domcontentloaded")
        page.get_by_role("button", name="Run short OceanSwim evaluation").wait_for(timeout=120_000)
        assert page.evaluate("navigator.serviceWorker.controller !== null")
        page.get_by_role("button", name="Run short OceanSwim evaluation").click()
        result = page.get_by_role("textbox", name="Result")
        expect(result).to_have_value(re.compile(r"Steps: 20; reward: .*; cache: available"), timeout=30_000)
        reward = result.input_value()
        page.wait_for_function("""async () => {
            const database = await new Promise((resolve, reject) => {
                const request = indexedDB.open("psrl-evaluation-cache", 1);
                request.onsuccess = () => resolve(request.result);
                request.onerror = () => reject(request.error);
            });
            return new Promise((resolve, reject) => {
                const request = database.transaction("values", "readonly").objectStore("values").get("cache");
                request.onsuccess = () => resolve(request.result != null);
                request.onerror = () => reject(request.error);
            });
        }""", timeout=15_000)
        page.reload(wait_until="domcontentloaded")
        page.get_by_role("button", name="Read cached result").wait_for(timeout=120_000)
        page.get_by_role("button", name="Read cached result").click()
        expect(result).to_have_value("Cached reward: " + reward.split("reward: ", 1)[1].split(";", 1)[0])

        page.goto(base + "index.html", wait_until="domcontentloaded")
        page.get_by_role("heading", name="Explorations in Posterior Sampling for Reinforcement Learning").wait_for(timeout=120_000)
        expect(page).to_have_title("PSRL")
        expect(page.get_by_role("listbox", name="Environment")).to_have_value("Big OceanSwim (10×10)")
        page.get_by_role("tab", name="Evaluation", exact=True).click()
        expect(page.get_by_role("tabpanel").get_by_text("WARNING! Browser mode computation will be SLOW: consider downloading the repo.", exact=True)).to_be_visible()
        expect(page.get_by_role("table")).to_be_visible()
        expect(page.locator("table tr").nth(3).locator("td").nth(1)).to_have_text("8")
        expect(page.get_by_role("spinbutton", name="number input for Independent runs")).to_have_value("8")
        page.get_by_role("listbox", name="Task preset").click()
        expect(page.get_by_role("option", name="Big Maze (18×21)", exact=True)).to_have_count(0)
        page.get_by_role("option", name="Custom settings", exact=True).click()
        expect(page.get_by_text("Custom settings selected. Adjust the controls in Interactive training; current values are unchanged.", exact=False)).to_be_visible()
        expect(page.get_by_role("listbox", name="Task preset")).to_have_value("Custom settings")
        page.get_by_role("listbox", name="Task preset").click()
        page.get_by_role("option", name="Big RiverSwim (20 states)", exact=True).click()
        page.keyboard.press("Escape")
        expect(page.get_by_text("Cached default evaluation results were restored from published or local storage.", exact=False)).to_be_visible()
        page.get_by_role("tab", name="Interactive training", exact=True).click()
        expect(page.get_by_role("tabpanel").get_by_text("WARNING! Browser mode computation will be SLOW: consider downloading the repo.", exact=True)).to_be_visible()
        expect(page.get_by_role("checkbox", name="Big Maze (18×21)", include_hidden=True)).to_be_hidden()
        expect(page.get_by_role("listbox", name="Environment")).to_have_value("Big OceanSwim (10×10)")
        info = page.get_by_role("button", name="Information: Environment")
        expect(info).to_be_visible()
        assert info.evaluate("""button => {
            const header = button.parentElement.getBoundingClientRect();
            const icon = button.getBoundingClientRect();
            return header.right - icon.right < 5 && Math.abs((header.top + header.bottom) / 2 - (icon.top + icon.bottom) / 2) < 5;
        }""")
        info.click()
        expect(page.get_by_text("Choose a named variant, or adjust its individual parameters below.", exact=True)).to_be_visible()
        info.click()
        progress = page.get_by_role("textbox", name="Training progress")
        expect(progress).to_be_visible()
        assert progress.evaluate("element => element.clientHeight >= 100 && element.scrollHeight <= element.clientHeight + 2")
        expect(page.get_by_role("heading", name="Expected Return Heatmap & Greedy Policy", include_hidden=True)).to_be_hidden()
        expect(page.get_by_role("heading", name="Recent Trajectories and Sampled Expected Returns", include_hidden=True)).to_be_hidden()
        checkpoint = page.get_by_role("slider", name="Jump to checkpoint", include_hidden=True)
        checkpoint_number = page.get_by_role("spinbutton", name="number input for Jump to checkpoint", include_hidden=True)
        expect(checkpoint).to_be_hidden()
        expect(checkpoint_number).to_be_hidden()
        page.get_by_role("button", name="▶ Train", exact=True).click()
        expect(page.get_by_role("button", name="⏸ Pause", exact=True)).to_be_visible()
        expect(progress).to_have_value(
            re.compile(r"Steps: (?:[5-9]|[1-9]\d+|[1-9]\d{0,2}(?:,\d{3})+)\b"),
            timeout=60_000,
        )
        page.get_by_role("button", name="⏸ Pause", exact=True).click()
        expect(page.get_by_role("button", name="▶ Train", exact=True)).to_be_visible()
        page.get_by_role("listbox", name="Environment").click()
        page.get_by_role("option", name="OceanSwim (5×5)", exact=True).click()
        expect(page.get_by_role("heading", name="Returns & Reward per 18 Steps")).to_be_visible(timeout=30_000)
        expect(checkpoint).to_be_hidden()
        page.get_by_role("listbox", name="Environment").click()
        page.get_by_role("option", name="Big OceanSwim (10×10)", exact=True).click()
        expect(page.get_by_role("heading", name="Returns & Reward per 28 Steps")).to_be_visible(timeout=30_000)
        expect(checkpoint).to_be_visible()
        expect(checkpoint_number).to_be_hidden()
        assert page.locator("img").evaluate_all(
            "images => images.filter(image => image.src.startsWith('data:image/png')).length"
        ) >= 1
        expect(page.get_by_role("button", name="Fast-forward", exact=True)).to_have_count(0)
        checkpoint.focus()
        checkpoint.press("ArrowRight")
        expect(progress).to_have_value(re.compile(r"Steps: 100 \| Episode 4 \(28-step block\) \| Checkpoint: 100 training steps"), timeout=60_000)
        expect(page.get_by_text("Checkpoint: 100 steps", exact=True)).to_be_visible()
        assert progress.evaluate("element => element.clientHeight >= 100 && element.scrollHeight <= element.clientHeight + 2")
        expect(page.get_by_role("heading", name="Returns & Reward per 28 Steps")).to_be_visible()
        page.get_by_role("button", name="🎲 Hypothesis", exact=True).click()
        expect(progress).to_have_value(re.compile(r"Hypothesis rollout"), timeout=120_000)
        expect(page.get_by_role("heading", name="Expected Return Heatmap & Greedy Policy")).to_be_visible()
        expect(page.get_by_role("heading", name="Recent Trajectories and Sampled Expected Returns")).to_be_visible()
        page.get_by_role("listbox", name="Algorithm family").click()
        page.get_by_role("option", name="Model-free", exact=True).click()
        expect(page.get_by_role("listbox", name="Method", exact=True)).to_have_value("Q-learning (Watkins 1989)")
        expect(checkpoint).to_be_visible()
        checkpoint.focus()
        checkpoint.press("ArrowRight")
        expect(progress).to_have_value(re.compile(r"Steps: 200 \| Episode 8 \(28-step block\) \| Checkpoint: 200 training steps \| Big OceanSwim, Q-learning"), timeout=60_000)
        page.get_by_role("tab", name="Evaluation", exact=True).click()
        expect(page.get_by_role("listbox", name="Task preset")).to_be_visible()
        expect(page.get_by_role("listbox", name="Task preset")).to_have_value("Big OceanSwim (10×10)")
        expect(page.get_by_role("table")).to_be_visible()
        expect(page.locator("table tr").nth(3).locator("td").nth(1)).to_have_text("8")
        for name in ("PSRL (Thompson)", "BOSS", "R-Max", "Double Q-learning"):
            page.get_by_role("checkbox", name=name, exact=True).uncheck()
        expect(page.get_by_role("spinbutton", name="number input for Independent runs")).to_have_value("0")
        expect(page.get_by_text("No precomputed evaluation runs are available for these settings in Gradio Lite.", exact=False)).to_be_visible()
        page.get_by_role("checkbox", name="Double Q-learning", exact=True).check()
        expect(page.get_by_role("spinbutton", name="number input for Independent runs")).to_have_value("8")
        expect(page.locator("table tr").nth(3).locator("td").nth(1)).to_have_text("8")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="Use an already deployed site instead of starting a local server.")
    args = parser.parse_args()
    if args.url:
        smoke(args.url)
    else:
        handler = partial(SimpleHTTPRequestHandler, directory=str(SITE))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            smoke(f"http://127.0.0.1:{server.server_port}")
        finally:
            server.shutdown()
            server.server_close()

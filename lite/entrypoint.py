from evaluation.cache import initialize_browser_cache

await initialize_browser_cache()

from ui.layout import demo


demo.launch()

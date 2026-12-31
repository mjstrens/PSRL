import gradio as gr

from evaluation.cache import get_evaluation_cache, initialize_browser_cache
from training.loop import _advance_training_step
from training.session import ENVIRONMENT_OCEANSWIM, init_session

await initialize_browser_cache()


def run_short_evaluation():
    session = init_session(
        0.9, seed=7, environment=ENVIRONMENT_OCEANSWIM,
        ocean_swim={"size": 3}, algorithm="double_q",
    )
    for _ in range(20):
        _advance_training_step(session)
    cache = get_evaluation_cache()
    cache.put("lite-poc", "double_q", 0, 1, session["training_reward"])
    cached = cache.get("lite-poc", "double_q", 0, 1)
    return (
        f"Steps: {session['total_steps']}; "
        f"reward: {session['training_reward']:.3f}; "
        f"cache: {'available' if cached is not None else 'unavailable'}"
    )


def read_cache():
    cached = get_evaluation_cache().get("lite-poc", "double_q", 0, 1)
    return "No cached proof-of-concept result yet." if cached is None else f"Cached reward: {cached['reward']:.3f}"


with gr.Blocks(title="PSRL Gradio Lite proof of concept") as demo:
    gr.Markdown("## PSRL Gradio Lite proof of concept")
    gr.Markdown("Runs 20 OceanSwim steps with Double Q-learning and checks the cache.")
    run = gr.Button("Run short OceanSwim evaluation")
    read = gr.Button("Read cached result")
    output = gr.Textbox(label="Result")
    run.click(run_short_evaluation, outputs=output)
    read.click(read_cache, outputs=output)

demo.launch()

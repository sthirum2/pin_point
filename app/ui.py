"""Serve Gradio and the search API on one local origin."""
import os
from pathlib import Path

import gradio as gr
import uvicorn

from app.main import app
from app.retrieval.loader import index_dir, media_path
from app.sample import SAMPLE, build

WEB = Path(__file__).with_name("web")


def asset(name):
    return (WEB / name).read_text(encoding="utf-8")


def build_demo():
    night = index_dir() == SAMPLE.resolve()
    wildfire = index_dir() == Path("data/index/real").resolve()
    media = media_path()
    tag = "video" if media and media.suffix.lower() in {".mp4", ".webm"} else "audio"
    player = (f'<{tag} controls preload="metadata" src="/media"></{tag}>'
              if media else "<p>Transcript only · No recording configured</p>")
    if night:
        title = "A beginner’s guide to stargazing"
        series = "Field Notes &nbsp; / &nbsp; Synthetic narration"
        examples = ["How do I see in the dark?", "Where is the North Star?", "How do I capture star trails?"]
    elif wildfire:
        title = "Canadian wildfires and air quality"
        series = "Interview &nbsp; / &nbsp; Wildfire smoke"
        examples = ["Why is smoke reaching the US?", "What is particulate matter?", "Who is at risk?"]
    else:
        title, series, examples = "Your transcript", "Local index", []
    markup = (asset("search.html").replace("TITLE", title).replace("SERIES", series)
              .replace("PLAYER", player).replace("EXAMPLES", "".join(
                  f'<button type="button">{question}</button>' for question in examples)))
    with gr.Blocks(title="Pin-Point · Transcript search", analytics_enabled=False) as demo:
        gr.HTML(html_template=markup, js_on_load=asset("search.js"), container=False)
    return demo


def main():
    if index_dir() == SAMPLE.resolve() and not all(
        (SAMPLE / name).is_file() for name in ("audio.wav", "segments.pkl", "index.faiss")
    ):
        build()
    port = int(os.getenv("PORT", "7860"))
    gr.mount_gradio_app(app, build_demo(), path="/", css=asset("search.css"),
                        footer_links=[], server_port=port, ssr_mode=False)
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)


if __name__ == "__main__":
    main()

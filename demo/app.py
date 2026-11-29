"""The page: record or upload a clip, get a caption from each model.

    DEMO_ASSETS=<assets folder> python -m demo.app [--share]

Needs Gradio (demo/requirements.txt), which the training environment does
not have. The assets folder is built by demo/prepare_assets.py. Everything
that decides a caption is in demo/caption.py and demo/summary.py; this file
only lays out the page.
"""
from __future__ import annotations

try:                            # on a Hugging Face ZeroGPU Space; must come before torch
    import spaces
except ImportError:
    spaces = None

import argparse
import os
import shutil
import tempfile
from typing import Callable, Mapping, Optional

import gradio as gr
import numpy as np
import torch

from demo import assets as demo_assets
from demo.audio import MAX_SECONDS, AudioError, load_audio, windows
from demo.caption import describe
from demo.models import Beats, Captioner
from demo.summary import result_markdown
from model.device import best_device

SAMPLE_RATE = 16000
MAX_UPLOAD = "100mb"
GPU_SECONDS = 30                # asked of ZeroGPU per clip; a 30 s clip needs a few
KEEP_SECONDS = (600, 1800)      # every 10 minutes, delete uploads older than 30

# Gradio breaks table text anywhere, which splits words on a phone.
CSS = ".prose table th, .prose table td { word-break: normal; overflow-wrap: break-word; }"

TITLE = "Audio captioning: two models, side by side"
INTRO = f"""# {TITLE}

Record or upload a short clip and two captioning models describe what they hear.
Both listen through the same audio encoder (BEATs) and were trained on AudioCaps.
One writes with GPT-2 medium, the other with Qwen2.5-1.5B.
"""
HOW = f"""### How it works

* A clip is cut into 10-second parts, the length the models were trained on. Each part gets
  its own caption, and a longer clip also gets one line for the whole clip.
* Only the first {MAX_SECONDS:g} seconds are used.
* "Sounds detected" are the sound tags from BEATs that both models are given as a hint.
* The models describe sounds. Speech is described ("a man speaks"), not transcribed.
* Your clip is used only to make the captions and is deleted from the server within the hour.
"""
EXAMPLES_TITLE = "### Selected examples from the AudioCaps test set"


def make_captioner(beats: Beats, captioners: Mapping[str, Captioner], length_penalty: float,
                   gpu: Optional[Callable] = None) -> Callable[[Optional[str]], str]:
    """The function behind the Caption button: an audio file path in, Markdown out.

    Reading and checking the clip need no GPU, so they come first; `gpu`
    wraps only the part that runs the models.
    """
    def run_models(waveform: np.ndarray) -> list[dict]:
        return describe(waveform, beats, captioners, length_penalty)

    on_gpu = gpu(run_models) if gpu else run_models

    def caption(path: Optional[str]) -> str:
        if not path:
            raise gr.Error("Record or upload a clip first.", print_exception=False)
        try:
            waveform, cut = load_audio(path)
            wins = windows(waveform)
        except AudioError as error:
            message = str(error)
            raise gr.Error(message[0].upper() + message[1:] + ".", print_exception=False) from error
        # A silent clip does not need the models.
        rows = run_models(waveform) if all(w.near_silent for w in wins) else on_gpu(waveform)
        return result_markdown(rows, list(captioners), waveform.size / SAMPLE_RATE, cut, MAX_SECONDS)

    return caption


def build(beats: Beats, captioners: Mapping[str, Captioner], examples: list[dict], length_penalty: float,
          gpu: Optional[Callable] = None) -> gr.Blocks:
    caption = make_captioner(beats, captioners, length_penalty, gpu)
    names = list(captioners)
    with gr.Blocks(title=TITLE, delete_cache=KEEP_SECONDS) as page:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                clip = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                label=f"Your clip (the first {MAX_SECONDS:g} seconds are used)")
                button = gr.Button("Caption", variant="primary")
            with gr.Column(scale=2):
                result = gr.Markdown("The captions will appear here.")
        button.click(caption, inputs=clip, outputs=result, api_name="caption")

        if examples:
            gr.Markdown(EXAMPLES_TITLE)
            for example in examples:
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Audio(value=example["file"], type="filepath", interactive=False, show_label=False)
                        use = gr.Button("Use this clip", size="sm")
                    with gr.Column(scale=2):
                        gr.Markdown(result_markdown(example["rows"], names))
                use.click(lambda file=example["file"]: file, outputs=clip, api_visibility="private")
        gr.Markdown(HOW)
    return page


def served_copies(examples: list[dict]) -> tuple[list[dict], str]:
    """The examples with their clips copied into a folder of their own, and that folder.

    Gradio hands a file to the page as it is only when the file really lies in
    a folder declared static. A download from the Hugging Face Hub is a link
    into another folder, so it does not count: the players would get copies
    in the upload cache, and "Use this clip" is refused because the file is
    outside the working and the temporary folder. Real copies avoid both.
    """
    folder = tempfile.mkdtemp(prefix="demo-examples-")
    copies = []
    for example in examples:
        target = os.path.join(folder, os.path.basename(example["file"]))
        shutil.copyfile(example["file"], target)            # follows the link: a real file
        copies.append({**example, "file": target})
    return copies, folder


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Serve the captioning page.")
    p.add_argument("--share", action="store_true", help="Also give a public gradio.live link (72 hours)")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    folder = demo_assets.find_assets()
    device = torch.device(args.device) if args.device else best_device()
    beats, captioners = demo_assets.load_models(folder, device)
    examples, examples_folder = served_copies(demo_assets.load_examples(folder))
    penalty = float(demo_assets.read_info(folder)["length_penalty"])
    gpu = spaces.GPU(duration=GPU_SECONDS) if spaces is not None else None
    print(f"assets: {folder}  device: {device}  length penalty: {penalty:g}  examples: {len(examples)}")
    # Served as they are from their own folder, where the cleanup of uploads does not reach them.
    gr.set_static_paths([examples_folder])
    page = build(beats, captioners, examples, penalty, gpu)
    page.launch(share=args.share, server_name=args.host, server_port=args.port, max_file_size=MAX_UPLOAD, css=CSS)


if __name__ == "__main__":
    main()

"""The page. Needs Gradio, which the training environment does not have: there
these tests are skipped and the rest of the suite runs."""
import asyncio
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

gr = pytest.importorskip("gradio")

from demo import app, summary  # noqa: E402
from demo import assets as demo_assets  # noqa: E402
from demo.settings import LENGTH_PENALTY, MODELS  # noqa: E402

from .conftest import EXAMPLES  # noqa: E402

NAMES = [name for name, _ in MODELS]
RUN_OF = dict(zip(NAMES, ("xattn", "prefix")))


def own(world, name, clip, penalty="1"):
    run = world[RUN_OF[name]]
    path = run / ("preds_test.json" if penalty == "0" else f"decode/preds_test_lp{penalty}.json")
    return json.loads(path.read_text())[clip]["prediction"]


def table_lines(markdown):
    """The cells of each table line of a result."""
    lines = [l for l in markdown.split("\n\n")[0].split("\n")[2:]]
    return [[c.strip() for c in l.replace("\\|", "\0").strip("|").split("|")] for l in lines]


def cells(caption):
    """A caption as table_lines gives it back."""
    return summary.cell(caption).replace("\\|", "\0")


def joined(world, tmp_path, clips, name="long.wav", silence_after=None):
    """The clips' audio one after the other in one file (each cut to 10 s)."""
    parts = []
    for clip in clips:
        audio, sr = sf.read(world["audio"] / f"{clip}.wav")
        parts.append(audio[:10 * sr])
    if silence_after is not None:
        parts.insert(silence_after, np.zeros_like(parts[0]))
    sf.write(tmp_path / name, np.concatenate(parts), sr)
    return str(tmp_path / name)


@pytest.fixture(scope="module")
def caption(loaded):
    beats, captioners = loaded
    return app.make_captioner(beats, captioners, LENGTH_PENALTY)


def test_a_10_second_clip_gets_the_runs_own_caption_from_each_model(caption, loaded, world):
    text = caption(str(world["audio"] / "bbb_30.wav"))
    assert text.split("\n")[0] == "| Time | GPT-2 medium | Qwen2.5-1.5B |"
    (line,) = table_lines(text)
    assert line[0] == "0:00 to 0:10"
    assert line[1] == cells(own(world, NAMES[0], "bbb_30"))
    assert line[2] == cells(own(world, NAMES[1], "bbb_30"))
    # one window of full length: no summary and no notes, only the sounds the models were given
    (sounds,) = text.split("\n\n")[1:]
    shown = loaded[1][NAMES[0]].labels_shown(json.loads((world["feats"] / "labels_test.json").read_text())["bbb_30"])
    assert shown and sounds == "Sounds detected: " + ", ".join(shown)


def test_a_short_clip_is_captioned_and_says_it_was_repeated(caption, world):
    text = caption(str(world["audio"] / "ccc_5.wav"))
    (line,) = table_lines(text)
    assert line[0] == "0:00 to 0:03"
    assert text.split("\n\n")[2:] == ["The clip is shorter than 10 seconds, so it was repeated to fill 10 seconds, "
                                      "the length the models were trained on."]


def test_a_long_clip_gets_a_line_per_part_and_one_line_for_the_whole(caption, world, tmp_path):
    clips = ["bbb_30", "fff_20", "ccc_5"]           # 10 + 10 + 3 seconds
    text = caption(joined(world, tmp_path, clips))
    lines = table_lines(text)
    assert [l[0] for l in lines] == ["0:00 to 0:10", "0:10 to 0:20", "0:20 to 0:23"]
    for line, clip in zip(lines[:2], clips):        # full parts are captioned as the clips they came from
        assert line[1] == cells(own(world, NAMES[0], clip))
    blocks = text.split("\n\n")
    assert blocks[1] == "**The whole clip in one line**"
    assert blocks[2].startswith(f"* {NAMES[0]}: ") and f"\n* {NAMES[1]}: " in blocks[2]
    assert ", followed by " in blocks[2]
    assert blocks[3] == "Sounds detected"
    assert [l[:14] for l in blocks[4].split("\n")] == ["* 0:00 to 0:10", "* 0:10 to 0:20", "* 0:20 to 0:23"]
    assert blocks[5].startswith("The last part (0:20 to 0:23) is shorter than 10 seconds") and len(blocks) == 6


def test_only_the_first_30_seconds_are_used(caption, world, tmp_path):
    text = caption(joined(world, tmp_path, ["bbb_30", "fff_20", "bbb_30", "fff_20"]))
    assert [l[0] for l in table_lines(text)] == ["0:00 to 0:10", "0:10 to 0:20", "0:20 to 0:30"]
    assert text.split("\n\n")[-1] == "Only the first 30 seconds were used."


def test_a_silent_part_is_marked_and_left_out_of_the_one_line(caption, world, tmp_path):
    text = caption(joined(world, tmp_path, ["bbb_30", "fff_20"], silence_after=1))
    lines = table_lines(text)
    assert lines[1] == ["0:10 to 0:20", summary.SILENT, summary.SILENT]
    assert "near silence" not in text.split("\n\n")[2] and "0:10 to 0:20" not in text.split("\n\n")[4]
    assert text.split("\n\n")[-1] == f"Parts marked {summary.SILENT} were not captioned."


@pytest.mark.parametrize("make, message", [
    (lambda tmp: None, "Record or upload a clip first."),
    (lambda tmp: "", "Record or upload a clip first."),
    (lambda tmp: sf.write(tmp / "c.wav", 0.1 * np.ones(8000, dtype=np.float32), 16000) or str(tmp / "c.wav"),
     "The clip is 0.5 s long; record at least 1 s."),
    (lambda tmp: (tmp / "c.wav").write_text("not audio") and str(tmp / "c.wav"), "Could not read the audio file"),
])
def test_what_cannot_be_captioned_is_told_to_the_visitor(caption, tmp_path, make, message):
    with pytest.raises(gr.Error) as error:
        caption(make(tmp_path))
    assert error.value.message.startswith(message) and error.value.message.endswith(".")
    assert error.value.print_exception is False


class CountingGpu:
    """Stands in for spaces.GPU: counts what it wraps and what goes through it."""
    def __init__(self):
        self.wrapped, self.calls = 0, 0

    def __call__(self, function):
        self.wrapped += 1
        def through(*args, **kwargs):
            self.calls += 1
            return function(*args, **kwargs)
        return through


def test_only_the_models_run_on_the_gpu_and_only_when_there_is_something_to_caption(loaded, world, tmp_path):
    beats, captioners = loaded
    gpu = CountingGpu()
    caption = app.make_captioner(beats, captioners, LENGTH_PENALTY, gpu)
    assert (gpu.wrapped, gpu.calls) == (1, 0)
    with_gpu = caption(str(world["audio"] / "bbb_30.wav"))
    assert gpu.calls == 1
    assert with_gpu == app.make_captioner(beats, captioners, LENGTH_PENALTY)(str(world["audio"] / "bbb_30.wav"))

    with pytest.raises(gr.Error):                   # refused before a GPU is asked for
        caption(None)
    sf.write(tmp_path / "short.wav", 0.1 * np.ones(4000, dtype=np.float32), 16000)
    with pytest.raises(gr.Error):
        caption(str(tmp_path / "short.wav"))
    sf.write(tmp_path / "silent.wav", np.zeros(16000 * 12, dtype=np.float32), 16000)
    text = caption(str(tmp_path / "silent.wav"))
    assert gpu.calls == 1
    assert [l[1:] for l in table_lines(text)] == [[summary.SILENT] * 2] * 2
    assert "near silent" in text and "The whole clip" not in text


def test_the_length_penalty_given_is_the_one_used(loaded, world):
    beats, captioners = loaded
    clip = str(world["audio"] / "bbb_30.wav")
    differ = 0
    for penalty in ("0", "1"):
        (line,) = table_lines(app.make_captioner(beats, captioners, float(penalty))(clip))
        for i, name in enumerate(NAMES):
            assert line[1 + i] == cells(own(world, name, "bbb_30", penalty))
            differ += own(world, name, "bbb_30", "0") != own(world, name, "bbb_30", "1")
    assert differ, "the tiny models caption this clip the same at both penalties: the test shows nothing"


# ---------------------------------------------------------------- the page

@pytest.fixture(scope="module")
def page(assets, loaded):
    beats, captioners = loaded
    gr.set_static_paths([str(assets / "examples")])
    return app.build(beats, captioners, demo_assets.load_examples(assets), LENGTH_PENALTY)


def components(page, kind):
    return [c["props"] for c in page.get_config_file()["components"] if c["type"] == kind]


def test_page_takes_a_recording_or_an_upload(page):
    clip = components(page, "audio")[0]
    assert clip["sources"] == ["upload", "microphone"] and clip.get("interactive") is not False
    assert clip.get("value") is None and "30 seconds" in clip["label"]
    assert [b["value"] for b in components(page, "button")] == ["Caption"] + ["Use this clip"] * 3


def test_page_shows_the_examples_with_both_models_captions(page, assets, world):
    players = components(page, "audio")[1:]
    assert [p["value"]["path"] for p in players] == [str(assets / "examples" / f"{c}.wav") for c in EXAMPLES]
    assert all(p.get("interactive") is False for p in players)
    texts = [m["value"] for m in components(page, "markdown")]
    title = texts.index(app.EXAMPLES_TITLE)
    for text, clip in zip(texts[title + 1:title + 4], EXAMPLES):
        (line,) = table_lines(text)
        assert line[1:] == [cells(own(world, n, clip)) for n in NAMES]
        assert [b.split(":")[0] for b in text.split("\n\n")[1:]] == ["Sounds detected"]     # and no notes


def test_each_use_this_clip_button_puts_its_own_clip_in_the_input(page, assets):
    clip_input = [b for b in page.blocks.values() if type(b).__name__ == "Audio"][0]
    loads = [f for f in page.fns.values() if not f.inputs and f.outputs == [clip_input]]
    assert [f.fn() for f in loads] == [str(assets / "examples" / f"{c}.wav") for c in EXAMPLES]


def test_page_without_examples_has_no_examples_section(loaded):
    beats, captioners = loaded
    page = app.build(beats, captioners, [], LENGTH_PENALTY)
    assert len(components(page, "audio")) == 1
    assert app.EXAMPLES_TITLE not in [m["value"] for m in components(page, "markdown")]


def test_page_says_what_happens_to_a_clip(page):
    text = "\n".join(m["value"] for m in components(page, "markdown"))
    for phrase in ("10-second parts", "first 30 seconds", "not transcribed", "deleted from the server"):
        assert phrase in text
    assert "\u2014" not in text and "\u2013" not in text
    config = page.get_config_file()
    assert config["title"] == app.TITLE
    assert page.delete_cache == app.KEEP_SECONDS and app.KEEP_SECONDS[0] + app.KEEP_SECONDS[1] < 3600


def test_served_page_captions_an_upload_and_plays_the_examples(page, assets, world, caption):
    """The whole way: a running server, a file sent to it, the answer it sends back."""
    from urllib.request import urlopen

    from gradio_client import Client, handle_file
    _, url, _ = page.launch(prevent_thread_lock=True, quiet=True, max_file_size=app.MAX_UPLOAD)
    try:
        client = Client(url, verbose=False)
        assert list(client.view_api(return_format="dict")["named_endpoints"]) == ["/caption"]
        clip = str(world["audio"] / "ddd_10.wav")
        assert client.predict(handle_file(clip), api_name="/caption") == caption(clip)
        with pytest.raises(Exception, match="Record or upload a clip first"):
            client.predict(None, api_name="/caption")
        player = components(page, "audio")[1]["value"]
        with urlopen(url.rstrip("/") + player["url"]) as response:
            assert response.read() == (assets / "examples" / f"{EXAMPLES[0]}.wav").read_bytes()
    finally:
        page.close()


def test_main_serves_the_assets_with_their_own_length_penalty(assets, world, tmp_path, monkeypatch, capsys):
    """assets.json decides the penalty: the examples were captioned with it."""
    copy = tmp_path / "assets"
    shutil.copytree(assets, copy)
    info = demo_assets.read_info(copy)
    info["length_penalty"] = 0.0
    (copy / "assets.json").write_text(json.dumps(info))
    monkeypatch.setenv("DEMO_ASSETS", str(copy))
    launched = {}
    def launch(self, **kwargs):
        launched["page"], launched["kwargs"] = self, kwargs
    monkeypatch.setattr(gr.Blocks, "launch", launch)
    built = {}
    real_build = app.build
    def build(beats, captioners, examples, length_penalty, gpu=None):
        built.update(names=list(captioners), examples=examples, penalty=length_penalty, gpu=gpu)
        return real_build(beats, captioners, examples, length_penalty, gpu)
    monkeypatch.setattr(app, "build", build)

    app.main(["--device", "cpu", "--share", "--port", "7999"])
    assert built["names"] == NAMES and built["penalty"] == 0.0
    assert [e["clip"] for e in built["examples"]] == list(EXAMPLES)
    assert (built["gpu"] is None) == (app.spaces is None)
    assert launched["kwargs"] == {"share": True, "server_name": None, "server_port": 7999,
                                  "max_file_size": app.MAX_UPLOAD, "css": app.CSS}
    players = [p["value"]["path"] for p in components(launched["page"], "audio")[1:]]
    assert [Path(p).name for p in players] == [f"{c}.wav" for c in EXAMPLES]
    assert len({Path(p).parent for p in players}) == 1 and Path(players[0]).parent != copy / "examples"
    for p, c in zip(players, EXAMPLES):             # real copies in a folder of their own
        assert not Path(p).is_symlink() and Path(p).read_bytes() == (copy / "examples" / f"{c}.wav").read_bytes()
    assert "length penalty: 0" in capsys.readouterr().out


def test_main_refuses_without_assets(monkeypatch):
    monkeypatch.delenv("DEMO_ASSETS", raising=False)
    monkeypatch.delenv("DEMO_ASSETS_REPO", raising=False)
    with pytest.raises(SystemExit, match="set DEMO_ASSETS"):
        app.main([])


def linked_like_a_hub_download(assets, root):
    """A copy of the assets laid out as huggingface_hub lays out a download:
    every file is a link into another folder."""
    blobs, snapshot = root / "blobs", root / "snapshots" / "0123abcd"
    blobs.mkdir(parents=True)
    for n, f in enumerate(sorted(p for p in assets.rglob("*") if p.is_file())):
        shutil.copy(f, blobs / f"blob{n}")
        link = snapshot / f.relative_to(assets)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(blobs / f"blob{n}")
    return snapshot


def test_examples_from_a_hub_download_are_played_and_loaded_into_the_input(assets, tmp_path, monkeypatch):
    """On the Space the assets are links in ~/.cache, outside the working and the
    temporary folder. Gradio refuses to hand such a file to the page unless it is
    served as a static file, and a link whose target lies elsewhere is not one."""
    from urllib.request import urlopen

    from gradio import utils
    from gradio.context import LocalContext
    system_tmp = tmp_path / "system_tmp"
    system_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_tmp))       # so that the assets are outside it
    snapshot = linked_like_a_hub_download(assets, tmp_path / "hub")
    monkeypatch.setenv("DEMO_ASSETS", str(snapshot))
    started = {}
    real_launch = gr.Blocks.launch
    def launch(self, **kwargs):
        started["page"] = self
        started["url"] = real_launch(self, prevent_thread_lock=True, quiet=True, **{
            k: v for k, v in kwargs.items() if k in ("max_file_size", "css")})[1]
    monkeypatch.setattr(gr.Blocks, "launch", launch)
    app.main(["--device", "cpu"])
    page, url = started["page"], started["url"].rstrip("/")
    try:
        originals = [(assets / "examples" / f"{c}.wav").read_bytes() for c in EXAMPLES]
        players = [p["value"] for p in components(page, "audio")[1:]]
        for value, original in zip(players, originals):
            assert utils.is_static_file(value["path"])              # served as it is: not copied, not cleaned up
            with urlopen(url + value["url"]) as response:
                assert response.read() == original
        clip_input = [b for b in page.blocks.values() if type(b).__name__ == "Audio"][0]
        loads = [f for f in page.fns.values() if not f.inputs and f.outputs == [clip_input]]
        assert len(loads) == len(EXAMPLES)
        LocalContext.blocks.set(page)
        for load, original in zip(loads, originals):                # what a click on "Use this clip" runs
            (sent,) = asyncio.run(page.postprocess_data(load, load.fn(), None))
            with urlopen(url + sent["url"]) as response:
                assert response.read() == original
    finally:
        page.close()

"""The demo's path gives what the project's batch tools give: the same
features, the same sound labels, and the captions evaluate.py writes."""
import json
import shutil

import h5py
import numpy as np
import pytest
import torch

from demo import audio
from demo.caption import describe
from demo.models import Beats, Captioner
from demo.tests.conftest import CLIPS, LABELS_K, WIDTH
from retrieval.prompt_builder import build_prompt, select_sound_labels


def first_window(world, clip):
    waveform, _ = audio.load_audio(str(world["audio"] / f"{clip}.wav"))
    return audio.windows(waveform)[0]


@pytest.fixture(scope="module")
def stored(world):
    with h5py.File(world["feats"] / "audiocaps_test.hdf5", "r") as f:
        feats = {c: f[c][()] for c in f}
    return feats, json.loads((world["feats"] / "labels_test.json").read_text())


@pytest.mark.parametrize("clip", list(CLIPS))
def test_features_and_labels_equal_the_batch_jobs(world, beats, stored, clip):
    feats, labels = stored
    got = beats.features([first_window(world, clip).samples])[0]
    assert got.shape == feats[clip].shape == (124, WIDTH) and got.dtype == np.float32
    assert np.allclose(got, feats[clip], rtol=1e-4, atol=1e-5)
    got_labels = beats.labels(got)
    assert [name for name, _ in got_labels] == [name for name, _ in labels[clip]]
    assert [p for _, p in got_labels] == pytest.approx([p for _, p in labels[clip]], abs=2e-4)
    assert all(isinstance(p, float) and round(p, 4) == p for _, p in got_labels)


def test_windows_are_encoded_the_same_alone_or_together(world, beats):
    samples = [first_window(world, c).samples for c in list(CLIPS)[:3]]
    together = beats.features(samples)
    for i, s in enumerate(samples):
        assert np.allclose(beats.features([s])[0], together[i], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("model", ["xattn", "prefix"])
@pytest.mark.parametrize("penalty, where", [("0", "preds_test.json"), ("1", "decode/preds_test_lp1.json")])
def test_captions_from_the_wav_file_are_the_ones_evaluate_py_wrote(world, beats, captioners, model, penalty, where):
    """evaluate.py read the stored features and labels; the demo starts from
    the audio file and recomputes both."""
    own = json.loads((world[model] / where).read_text())
    assert set(own) == set(CLIPS)
    for clip in CLIPS:
        feats = beats.features([first_window(world, clip).samples])[0]
        out = captioners[model].caption(feats, beats.labels(feats), float(penalty))
        assert out["prediction"] == own[clip]["prediction"]
        assert out["raw_prediction"] == own[clip]["raw_prediction"]
        assert out["stop_reason"] == own[clip]["stop_reason"]


def test_generation_gets_the_training_jobs_settings_and_the_penalty_asked_for(world, beats, captioners, monkeypatch):
    """The tiny models never end a caption early, so the two penalties give the
    same text above. This checks the value itself reaches generation, next to
    the fixed settings of the training job's evaluation."""
    import demo.models as models
    calls = []
    real = models.generate_caption

    def spy(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)
    monkeypatch.setattr(models, "generate_caption", spy)
    feats = beats.features([first_window(world, "bbb_30").samples])[0]
    for name, captioner in captioners.items():
        for penalty in (0.0, 1.0, 1.5):
            captioner.caption(feats, beats.labels(feats), penalty)
            call = calls[-1]
            assert call["length_penalty"] == penalty
            assert (call["num_beams"], call["max_new_tokens"]) == (3, 60)
            assert call["eos_id"] == captioner.tokenizer.eos_token_id and call["model"] is captioner.model
            assert call["decoder_start_id"] == captioner.start_id
            assert tuple(call["encoder_hidden"].shape) == (1, 124, WIDTH)
            assert captioner.tokenizer.decode(call["prompt_ids"]).endswith("This audio sounds like")
    captioners["xattn"].caption(feats, beats.labels(feats))
    assert calls[-1]["length_penalty"] == 0.0                # the training job's value unless asked otherwise


def test_the_prompt_shows_the_labels_the_checkpoint_was_trained_with(captioners, beats, world):
    feats = beats.features([first_window(world, "aaa_0").samples])[0]
    entries = beats.labels(feats)
    for captioner in captioners.values():
        assert (captioner.labels_k, captioner.labels_min_prob) == (LABELS_K, 0.1)
        shown = captioner.labels_shown(entries)
        assert shown == select_sound_labels(entries, LABELS_K, 0.1) and 1 <= len(shown) <= LABELS_K
        out = captioner.caption(feats, entries)
        assert out["labels_shown"] == shown and out["prompt"] == build_prompt([], shown)
        assert out["prompt"].startswith("Sounds: ") and out["prompt"].endswith("This audio sounds like")


def test_different_labels_or_different_audio_change_the_caption(captioners, beats, world):
    """Both inputs reach the model."""
    feats = {c: beats.features([first_window(world, c).samples])[0] for c in ("aaa_0", "bbb_30")}
    for captioner in captioners.values():
        base = captioner.caption(feats["aaa_0"], [["speech", 0.9], ["dog", 0.5], ["rain", 0.01]])
        other_labels = captioner.caption(feats["aaa_0"], [["rain", 0.9], ["dog", 0.01], ["speech", 0.01]])
        other_audio = captioner.caption(-3 * feats["bbb_30"], [["speech", 0.9], ["dog", 0.5], ["rain", 0.01]])
        assert base["prompt"] != other_labels["prompt"]
        assert base["raw_prediction"] != other_labels["raw_prediction"]
        assert base["raw_prediction"] != other_audio["raw_prediction"]


def test_describe_gives_one_row_per_window(world, beats, captioners):
    waveform, _ = audio.load_audio(str(world["audio"] / "aaa_0.wav"))        # 12 s: two windows
    rows = describe(waveform, beats, captioners, length_penalty=1.0)
    assert [(r["start"], r["end"], r["looped"]) for r in rows] == [(0.0, 10.0, False), (10.0, 12.0, True)]
    own = {m: json.loads((world[m] / "decode" / "preds_test_lp1.json").read_text()) for m in captioners}
    assert rows[0]["captions"] == {m: own[m]["aaa_0"]["prediction"] for m in captioners}
    for row in rows:
        assert set(row["captions"]) == set(row["details"]) == {"xattn", "prefix"}
        assert len(row["labels"]) == 3 and not row["near_silent"]
        assert all(row["details"][m]["prediction"] == row["captions"][m] for m in captioners)


def test_describe_skips_a_silent_window(world, beats, captioners):
    loud, _ = audio.load_audio(str(world["audio"] / "bbb_30.wav"))
    clip = np.concatenate([loud, np.zeros_like(loud), loud[: 5 * 16000]])
    rows = describe(clip, beats, captioners)
    assert [r["near_silent"] for r in rows] == [False, True, False]
    assert rows[1]["labels"] == [] and rows[1]["captions"] == {} and rows[1]["details"] == {}
    alone = describe(loud, beats, captioners)
    assert rows[0]["captions"] == alone[0]["captions"] and rows[0]["labels"] == alone[0]["labels"]
    assert describe(np.zeros(3 * 16000, dtype=np.float32), beats, captioners)[0]["captions"] == {}


def test_silent_windows_are_not_sent_to_beats(world, beats, captioners, monkeypatch):
    loud, _ = audio.load_audio(str(world["audio"] / "bbb_30.wav"))
    seen = []
    real = beats.features
    monkeypatch.setattr(beats, "features", lambda samples: (seen.append(len(samples)), real(samples))[1])
    describe(np.concatenate([loud, np.zeros_like(loud), loud]), beats, {})
    describe(np.zeros(3 * 16000, dtype=np.float32), beats, {})
    assert seen == [2]                                      # two windows with sound; nothing for the silent clip


@pytest.mark.parametrize("change, message", [
    ({"rag": True, "retrieval_k": 3}, "retrieved captions"),
    ({"feature_layers": [1, 2]}, "several BEATs layers"),
    ({"zero_audio": True}, "no-audio control"),
])
def test_runs_the_demo_cannot_serve_are_refused_before_loading(world, tmp_path, change, message):
    run = tmp_path / "run"
    shutil.copytree(world["xattn"], run)
    config = json.loads((run / "config.json").read_text())
    (run / "config.json").write_text(json.dumps({**config, **change}))
    with pytest.raises(SystemExit, match=message):
        Captioner(str(run), torch.device("cpu"))
    with pytest.raises(SystemExit, match="not a finished run"):
        Captioner(str(tmp_path / "nowhere"), torch.device("cpu"))


def test_a_beats_checkpoint_without_the_classifier_is_refused(tmp_path):
    from demo.tests.conftest import BEATS_CFG
    from model.beats import BEATs, BEATsConfig
    cfg = {**BEATS_CFG, "finetuned_model": False}
    torch.save({"cfg": cfg, "model": BEATs(BEATsConfig(cfg)).state_dict()}, tmp_path / "pre.pt")
    with pytest.raises(SystemExit, match="no AudioSet classifier"):
        Beats(str(tmp_path / "pre.pt"), torch.device("cpu"))

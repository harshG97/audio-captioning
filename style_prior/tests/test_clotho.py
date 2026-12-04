"""Another dataset (Clotho): its caption files, its features, and decoding it
with a run trained elsewhere."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import soundfile

from data.access_id import build_access_id_column
from data.extract_beats_features import CLIP_SAMPLES, SAMPLE_RATE
from style_prior import by_style, clotho_captions, clotho_features, decode, summarize
from style_prior.tests.conftest import ENC_LEN, HIDDEN

# ---------- caption files ----------

RAW = {
    "development": {"Rain on a roof.wav": ["Rain falls on a tin roof", "A  heavy rain is falling.", "rain hits a roof .",
                                           "Water, lots of it, pours down!", "It is raining on a roof"],
                    "door 12.wav": ["A door closes", "Someone shuts a door.", "A wooden door is shut",
                                    "The door closes loudly", "A door slams"]},
    "validation": {"birds.wav": ["Birds chirp in a forest"] * 5},
    "evaluation": {"engine_idle.wav": ["An engine idles nearby", "A car engine runs", "An engine is running.",
                                       "A motor idles", "The engine of a car idles"]},
}


def write_clotho(folder: Path, raw=RAW) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for split, clips in raw.items():
        rows = [{"file_name": name, **{f"caption_{i + 1}": c for i, c in enumerate(caps)}}
                for name, caps in clips.items()]
        pd.DataFrame(rows).to_csv(folder / f"clotho_captions_{split}.csv", index=False)
    return folder


@pytest.mark.parametrize("raw, want", [
    ("A dog barks", "a dog barks."),
    ("a dog barks.", "a dog barks."),
    ("  A  dog\tbarks . ", "a dog barks."),
    ("A dog barks!!", "a dog barks."),
    ("A dog barks...", "a dog barks."),
    ("Rain, wind, and thunder", "rain, wind, and thunder."),
    ("A man says hello, then leaves;", "a man says hello, then leaves."),
    ("The A.M. radio plays", "the a.m. radio plays."),
])
def test_captions_take_the_form_of_the_training_captions(raw, want):
    assert clotho_captions.normalise(raw) == want
    assert clotho_captions.normalise(want) == want                   # and stay there


def test_full_stops_inside_a_caption_are_counted_not_changed(tmp_path, capsys):
    raw = {split: dict(clips) for split, clips in RAW.items()}
    raw["validation"] = {"birds.wav": ["Birds chirp. Then a dog barks", "The A.M. radio plays"] + ["Birds chirp"] * 3}
    clotho_captions.main(["--clotho_dir", str(write_clotho(tmp_path / "clotho", raw)), "--out_dir", str(tmp_path / "out")])
    assert list(pd.read_csv(tmp_path / "out" / "val.csv")["caption"][:2]) == ["birds chirp. then a dog barks.",
                                                                              "the a.m. radio plays."]
    assert "full stop before their end" in capsys.readouterr().out
    assert json.loads((tmp_path / "out" / "captions.json").read_text())["splits"]["val"]["full_stop_inside"] == 2


def test_an_empty_caption_is_an_error():
    with pytest.raises(ValueError, match="empty"):
        clotho_captions.normalise(" . ")


def test_caption_files(tmp_path, capsys):
    out = tmp_path / "out"
    clotho_captions.main(["--clotho_dir", str(write_clotho(tmp_path / "clotho")), "--out_dir", str(out)])
    train = pd.read_csv(out / "train.csv")
    assert list(train.columns) == ["file_name", "caption"]
    assert list(train["file_name"]) == ["Rain on a roof.wav"] * 5 + ["door 12.wav"] * 5       # the file's order
    assert list(train["caption"][:5]) == ["rain falls on a tin roof.", "a heavy rain is falling.", "rain hits a roof.",
                                          "water, lots of it, pours down.", "it is raining on a roof."]
    assert len(pd.read_csv(out / "val.csv")) == 5 and len(pd.read_csv(out / "test.csv")) == 5
    # Every caption is lower case and ends in exactly one full stop, as in data/paper_split.
    for split in ("train", "val", "test"):
        captions = pd.read_csv(out / f"{split}.csv")["caption"]
        assert (captions == captions.str.lower()).all()
        assert captions.str.fullmatch(r".*[^.\s!?]\.").all()
    # The clip ids are the ones the features are keyed by.
    assert set(build_access_id_column(train, "clotho")["access_id"]) == {"Rain on a roof", "door 12"}
    # The language model's caption set is the development captions and nothing else.
    assert json.loads((out / "clotho.json").read_text()) == list(train["caption"])
    record = json.loads((out / "captions.json").read_text())
    assert record["splits"]["train"] == {"source": "clotho_captions_development.csv", "n_clips": 2, "n_captions": 10,
                                         "mean_words": record["splits"]["train"]["mean_words"],
                                         "changed": {"case": 9, "ending": 8, "spaces": 1},
                                         "full_stop_inside": 0}
    printed = capsys.readouterr().out
    assert "train   development      2        10" in printed and "clotho.json (10 captions)" in printed
    assert sorted(p.name for p in out.iterdir()) == ["captions.json", "clotho.json", "test.csv", "train.csv", "val.csv"]
    # Written again, they are the same files (both Slurm stages write them).
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    clotho_captions.main(["--clotho_dir", str(tmp_path / "clotho"), "--out_dir", str(out)])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_a_caption_file_that_is_not_utf8_is_still_read(tmp_path, capsys):
    folder = write_clotho(tmp_path / "clotho")
    path = folder / "clotho_captions_validation.csv"
    path.write_bytes(path.read_text().replace("Birds chirp in a forest", "Birds chirp in a caf\u00e9", 1).encode("latin-1"))
    clotho_captions.main(["--clotho_dir", str(folder), "--out_dir", str(tmp_path / "out")])
    assert "clotho_captions_validation.csv is not UTF-8; read as Latin-1" in capsys.readouterr().out
    assert pd.read_csv(tmp_path / "out" / "val.csv")["caption"][0] == "birds chirp in a caf\u00e9."


@pytest.mark.parametrize("change, message", [
    (lambda raw: raw["development"].update({"door 12.flac": ["A door"] * 5}), "two files share the clip id 'door 12'"),
    (lambda raw: raw["validation"].update({"wind.wav": ["Wind blows"] * 4 + ["  "]}), "do not have five captions"),
])
def test_caption_files_that_are_refused(tmp_path, change, message):
    raw = {split: dict(clips) for split, clips in RAW.items()}
    change(raw)
    with pytest.raises(SystemExit, match=message):
        clotho_captions.main(["--clotho_dir", str(write_clotho(tmp_path / "clotho", raw)), "--out_dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_a_development_clip_named_like_a_scored_one_stays_out_of_the_language_model(tmp_path, capsys):
    raw = {split: dict(clips) for split, clips in RAW.items()}
    # The same recording in two splits (four captions the same), and another recording under a name already used.
    raw["evaluation"]["door 12.wav"] = RAW["development"]["door 12.wav"][:4] + ["A door bangs shut"]
    raw["validation"]["Rain on a roof.flac"] = ["Wind in the trees"] * 5
    raw["validation"]["engine_idle.wav"] = ["A boat engine hums"] * 5            # validation and evaluation only
    raw["development"]["wind.wav"] = ["Wind blows hard"] * 5                     # in no other split
    out = tmp_path / "out"
    clotho_captions.main(["--clotho_dir", str(write_clotho(tmp_path / "clotho", raw)), "--out_dir", str(out)])
    printed = capsys.readouterr().out
    assert "left out of train.csv and clotho.json: 'door 12', a name that is also in evaluation (4 of 5 captions the same there)" in printed
    assert "left out of train.csv and clotho.json: 'Rain on a roof', a name that is also in validation (0 of 5 captions the same there)" in printed
    assert "note: 'engine_idle' is a name in both validation and evaluation (0 of 5 captions the same)" in printed
    assert set(pd.read_csv(out / "train.csv")["file_name"]) == {"wind.wav"}
    assert json.loads((out / "clotho.json").read_text()) == ["wind blows hard."] * 5
    # The scored splits are whole: they are what they are in the dataset.
    assert len(pd.read_csv(out / "test.csv")) == 10 and len(pd.read_csv(out / "val.csv")) == 15
    record = json.loads((out / "captions.json").read_text())
    assert record["left_out_of_train"] == [
        {"clip": "Rain on a roof", "also_in": "validation", "same_captions": 0},
        {"clip": "door 12", "also_in": "evaluation", "same_captions": 4}]
    assert record["in_validation_and_evaluation"] == [{"clip": "engine_idle", "same_captions": 0}]
    assert record["splits"]["train"]["n_clips"] == 1 and record["splits"]["train"]["n_captions"] == 5
    assert record["splits"]["test"]["n_clips"] == 2
    # With no development clip left, there is nothing to train a language model on.
    del raw["development"]["wind.wav"]
    with pytest.raises(SystemExit, match="every development clip has a name"):
        clotho_captions.main(["--clotho_dir", str(write_clotho(tmp_path / "clotho2", raw)), "--out_dir", str(tmp_path / "out2")])


def test_only_the_shared_clip_is_left_out_and_matching_captions_are_counted(tmp_path, capsys):
    raw = {split: dict(clips) for split, clips in RAW.items()}
    raw["evaluation"]["door 12.wav"] = ["Something else entirely"] * 5
    raw["validation"]["other birds.wav"] = ["rain falls on a tin roof"] * 5      # a development caption, another clip
    out = tmp_path / "out"
    clotho_captions.main(["--clotho_dir", str(write_clotho(tmp_path / "clotho", raw)), "--out_dir", str(out)])
    train = pd.read_csv(out / "train.csv")
    assert set(train["file_name"]) == {"Rain on a roof.wav"} and len(train) == 5
    assert json.loads((out / "clotho.json").read_text()) == list(train["caption"])
    assert "captions that are word for word in train.csv: val 5 of 10, test 0 of 10" in capsys.readouterr().out
    assert json.loads((out / "captions.json").read_text())["captions_word_for_word_in_train"] == {"val": 5, "test": 0}


def test_stops_when_the_files_are_not_separate_splits(tmp_path):
    raw = {split: dict(clips) for split, clips in RAW.items()}
    many = {f"clip {i}.wav": [f"Sound number {i}"] * 5 for i in range(clotho_captions.MAX_SHARED + 1)}
    raw["development"].update(many)
    raw["evaluation"].update(many)
    with pytest.raises(SystemExit, match="21 development clips have a name that is also in validation or evaluation"):
        clotho_captions.main(["--clotho_dir", str(write_clotho(tmp_path / "clotho", raw)), "--out_dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
    del raw["development"]["clip 0.wav"]                                         # twenty: reported, not refused
    clotho_captions.main(["--clotho_dir", str(write_clotho(tmp_path / "clotho", raw)), "--out_dir", str(tmp_path / "out")])
    assert len(json.loads((tmp_path / "out" / "captions.json").read_text())["left_out_of_train"]) == 20


def test_a_missing_file_or_column_is_named(tmp_path):
    folder = write_clotho(tmp_path / "clotho")
    (folder / "clotho_captions_validation.csv").unlink()
    with pytest.raises(SystemExit, match="clotho_captions_validation.csv"):
        clotho_captions.main(["--clotho_dir", str(folder), "--out_dir", str(tmp_path / "out")])
    pd.DataFrame([{"file_name": "a.wav", "caption": "a dog"}]).to_csv(folder / "clotho_captions_validation.csv", index=False)
    with pytest.raises(SystemExit, match="has no column"):
        clotho_captions.main(["--clotho_dir", str(folder), "--out_dir", str(tmp_path / "out")])


# ---------- windows ----------

def seconds(n: float) -> np.ndarray:
    return np.arange(int(n * SAMPLE_RATE), dtype=np.float32)


@pytest.mark.parametrize("length, n_windows", [(4, 1), (10, 1), (11.9, 1), (12, 2), (15, 2), (20, 2), (21.9, 2),
                                               (22, 3), (25, 3), (30, 3), (31.5, 3), (45, 3)])
def test_a_clip_is_cut_into_windows_of_ten_seconds(length, n_windows):
    wave = seconds(length)
    pieces = clotho_features.windows(wave, "windows")
    assert len(pieces) == n_windows and all(p.shape == (CLIP_SAMPLES,) for p in pieces)
    # Every full window is the clip's own audio, in order.
    for i, piece in enumerate(pieces):
        own = wave[i * CLIP_SAMPLES:(i + 1) * CLIP_SAMPLES]
        assert np.array_equal(piece[:own.size], own)
        if own.size < CLIP_SAMPLES:                                  # a shorter last piece is repeated to fill 10 s
            assert np.array_equal(piece[own.size:2 * own.size], own[:CLIP_SAMPLES - own.size])
    assert np.array_equal(clotho_features.windows(wave, "first10")[0], pieces[0])


def test_first10_is_what_the_feature_job_does_and_short_clips_agree():
    from data.extract_beats_features import fit_to_clip
    for length in (3, 10, 11.9, 25):
        first, = clotho_features.windows(seconds(length), "first10")
        assert np.array_equal(first, fit_to_clip(seconds(length)))
    for length in (3, 10, 11.9):                                     # up to 12 s both variants see the same audio
        assert np.array_equal(clotho_features.windows(seconds(length), "windows"),
                              clotho_features.windows(seconds(length), "first10"))
    with pytest.raises(ValueError, match="empty"):
        clotho_features.windows(seconds(0), "windows")
    with pytest.raises(ValueError, match="variant"):
        clotho_features.windows(seconds(5), "all")


# ---------- features ----------

class FakeBEATs:
    """Stands in for BEATsEncoder: 4 vectors of 3 per window, each a mean of a
    stretch of the window, so different audio gives different features."""
    calls = []

    def __init__(self, model, device, pool=4, layers=None):
        self.pool, self.scale = pool, getattr(model, "scale", 1.0)

    def __call__(self, waveforms):
        FakeBEATs.calls.append(len(waveforms))
        assert all(w.shape == (CLIP_SAMPLES,) for w in waveforms)
        stretch = CLIP_SAMPLES // 4
        feats = np.stack([[[w[i * stretch:(i + 1) * stretch].mean() * k * self.scale for k in (1.0, 2.0, 3.0)]
                           for i in range(4)] for w in waveforms])
        return feats.astype(np.float32), None


class Weights:
    scale = 1.0


def write_wav(path: Path, length: float, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wave = np.random.default_rng(seed).uniform(-0.5, 0.5, int(length * SAMPLE_RATE)).astype(np.float32)
    soundfile.write(path, wave, SAMPLE_RATE, subtype="FLOAT")


@pytest.fixture
def audio(tmp_path, monkeypatch):
    """The runs' own audio and stored features (4 clips), and three Clotho clips of 5, 15 and 25 s."""
    monkeypatch.setattr(clotho_features, "BEATsEncoder", FakeBEATs)
    monkeypatch.setattr(clotho_features, "load_beats", lambda path: (Weights(), {}))
    FakeBEATs.calls = []
    home_audio, like = tmp_path / "audiocaps_audio", tmp_path / "features_beats"
    like.mkdir()
    (like / "encoder.txt").write_text("beats BEATs_x.pt pool=4\n")
    home = [("vidA", 0, 10), ("vidB", 30, 10), ("vidC", 5, 9.5), ("vidD", 70, 13)]      # one short, one long clip
    pd.DataFrame([{"youtube_id": y, "start_time": s, "caption": "a sound."} for y, s, _ in home]
                 ).to_csv(tmp_path / "home_test.csv", index=False)
    encoder = FakeBEATs(Weights(), "cpu")
    with h5py.File(like / "audiocaps_test.hdf5", "w") as f:
        for i, (y, s, length) in enumerate(home):
            write_wav(home_audio / f"{y}_{s}.wav", length, seed=i)
            wave, _ = soundfile.read(home_audio / f"{y}_{s}.wav", dtype="float32")
            f.create_dataset(f"{y}_{s}", data=encoder(clotho_features.windows(wave, "first10"))[0][0])
    clotho_audio = tmp_path / "clotho" / "evaluation"
    clips = {"short one.wav": 5, "middle.wav": 15, "long, one.wav": 25}
    for i, (name, length) in enumerate(clips.items()):
        write_wav(clotho_audio / name, length, seed=10 + i)
    pd.DataFrame([{"file_name": name, "caption": f"caption {j}."} for name in clips for j in range(5)]
                 ).to_csv(tmp_path / "test.csv", index=False)
    FakeBEATs.calls = []
    return {"like": like, "home_audio": home_audio, "home_csv": tmp_path / "home_test.csv",
            "clotho_audio": clotho_audio, "csv": tmp_path / "test.csv", "root": tmp_path}


def extract(audio, variant, out, *extra, checkpoint="/models/BEATs_x.pt", check=4):
    clotho_features.main(["--checkpoint", checkpoint, "--like", str(audio["like"]),
                          "--audio_dir", str(audio["clotho_audio"]), "--captions_csv", str(audio["csv"]),
                          "--split", "test", "--variant", variant, "--output_dir", str(out),
                          "--check_audio_dir", str(audio["home_audio"]), "--check_csv", str(audio["home_csv"]),
                          "--check", str(check), "--device", "cpu", *extra])


def test_features_of_long_clips(audio, capsys):
    out = audio["root"] / "features_clotho_windows"
    extract(audio, "windows", out)
    printed = capsys.readouterr().out
    assert "encoder check: 4 of 4 clips encoded again match" in printed
    assert "1 clips with 4 vectors, 1 clips with 8 vectors, 1 clips with 12 vectors" in printed
    assert (out / "features.txt").read_text() == "beats BEATs_x.pt pool=4 variant=windows dataset=clotho\n"
    assert not list(out.glob("*.tmp"))
    encoder = FakeBEATs(Weights(), "cpu")
    with h5py.File(out / "clotho_test.hdf5", "r") as f:
        assert set(f.keys()) == {"short one", "middle", "long, one"}                  # the clip ids of the CSV
        for name in ("short one.wav", "middle.wav", "long, one.wav"):
            wave, _ = soundfile.read(audio["clotho_audio"] / name, dtype="float32")
            want = np.concatenate(list(encoder(clotho_features.windows(wave, "windows"))[0]))
            got = f[Path(name).stem][()]
            assert got.dtype == np.float32 and np.allclose(got, want)

    # first10 in a folder of its own: the first window of each clip, and nothing more.
    first = audio["root"] / "features_clotho_first10"
    extract(audio, "first10", first)
    with h5py.File(first / "clotho_test.hdf5", "r") as a, h5py.File(out / "clotho_test.hdf5", "r") as b:
        for clip in a:
            assert a[clip].shape == (4, 3) and np.allclose(a[clip][()], b[clip][:4])


def test_windows_of_several_clips_are_encoded_together_and_handed_back_in_order(audio):
    files = clotho_features.clip_files(str(audio["clotho_audio"]), str(audio["csv"]), "clotho")
    assert [clip for clip, _ in files] == ["short one", "middle", "long, one"]       # five rows a clip, listed once
    FakeBEATs.calls = []
    encoder = FakeBEATs(Weights(), "cpu")
    together = dict(clotho_features.encode(files, encoder, "windows", batch_size=4))
    assert FakeBEATs.calls == [4, 2]                                                # 1 + 2 + 3 windows, four at a time
    one_by_one = dict(clotho_features.encode(files, encoder, "windows", batch_size=1))
    for clip in together:
        assert np.array_equal(together[clip], one_by_one[clip])
    assert [together[c].shape[0] for c in ("short one", "middle", "long, one")] == [4, 8, 12]


def test_a_second_pass_keeps_the_file_and_another_variant_is_refused(audio, capsys):
    out = audio["root"] / "features_clotho_windows"
    extract(audio, "windows", out)
    before = (out / "clotho_test.hdf5").stat().st_mtime_ns
    capsys.readouterr()
    extract(audio, "windows", out)
    assert "kept (3 clips)" in capsys.readouterr().out
    assert (out / "clotho_test.hdf5").stat().st_mtime_ns == before
    with pytest.raises(SystemExit, match="was built with 'beats BEATs_x.pt pool=4 variant=windows dataset=clotho'"):
        extract(audio, "first10", out)


def test_stops_when_the_encoder_is_not_the_runs_own(audio):
    out = audio["root"] / "features_clotho"
    # The stored features came from other weights: the same name, another model.
    Weights.scale = 1.5
    try:
        with pytest.raises(SystemExit, match="encoder check failed: 4 of 4 clips encoded again differ"):
            extract(audio, "windows", out)
    finally:
        Weights.scale = 1.0
    assert not out.exists()                                                         # nothing was written
    # The last digits may differ (another GPU, another batch); that much is let through.
    Weights.scale = 1.001
    try:
        extract(audio, "windows", audio["root"] / "features_close")
    finally:
        Weights.scale = 1.0
    with pytest.raises(SystemExit, match="was built with BEATs_x.pt, not BEATs_other.pt"):
        extract(audio, "windows", out, checkpoint="/models/BEATs_other.pt")
    # Other pooling: the stored features have another shape.
    with h5py.File(audio["like"] / "audiocaps_test.hdf5", "a") as f:
        data = f["vidA_0"][()]
        del f["vidA_0"]
        f.create_dataset("vidA_0", data=np.concatenate([data, data]))
    with pytest.raises(SystemExit, match="shape"):
        extract(audio, "windows", out)
    assert not out.exists()


@pytest.mark.parametrize("line, message", [
    ("beats BEATs_x.pt pool=4 layers=4,8,12", "single-layer BEATs features only"),
    ("clap laion/clap-htsat-fused", "single-layer BEATs features only"),
])
def test_features_folders_it_cannot_follow(audio, line, message):
    (audio["like"] / "encoder.txt").write_text(line + "\n")
    with pytest.raises(SystemExit, match=message):
        extract(audio, "windows", audio["root"] / "out")


def test_other_refusals(audio):
    out = audio["root"] / "out"
    with pytest.raises(SystemExit, match="the check needs 5"):
        extract(audio, "windows", out, check=5)                      # only four clips to check against
    with pytest.raises(SystemExit, match="--check must be 1 or more"):
        extract(audio, "windows", out, check=0)
    with pytest.raises(SystemExit, match="give this dataset its own"):
        extract(audio, "windows", audio["like"])
    (audio["like"] / "encoder.txt").unlink()
    with pytest.raises(SystemExit, match="no encoder.txt"):
        extract(audio, "windows", out)
    (audio["like"] / "encoder.txt").write_text("beats BEATs_x.pt pool=4\n")
    (audio["clotho_audio"] / "middle.wav").unlink()
    with pytest.raises(SystemExit, match="1 of 3 clips .* have no audio"):
        extract(audio, "windows", out)
    assert not out.exists()


# ---------- features, with the project's own BEATs code ----------

BEATS_CFG = dict(input_patch_size=16, embed_dim=32, encoder_layers=2, encoder_embed_dim=48,
                 encoder_ffn_embed_dim=96, encoder_attention_heads=4, relative_position_embedding=True,
                 num_buckets=32, max_distance=128, gru_rel_pos=True, deep_norm=True,
                 layer_wise_gradient_decay_ratio=0.6, conv_pos=16, conv_pos_groups=4,
                 finetuned_model=True, predictor_class=3)


def tiny_beats(path: Path, seed: int) -> Path:
    import torch
    from model.beats import BEATs, BEATsConfig
    torch.manual_seed(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": BEATS_CFG, "model": BEATs(BEATsConfig(BEATS_CFG)).state_dict(), "label_dict": {}}, path)
    return path


def test_against_features_the_feature_job_itself_wrote(tmp_path, capsys):
    """A tiny BEATs through the real code on both sides: the runs' features are
    written by data/extract_beats_features.py, and this script must reproduce
    them, at 44.1 kHz, before it writes its own."""
    import data.extract_beats_features as stock
    checkpoint = tiny_beats(tmp_path / "models" / "tiny_beats.pt", seed=0)
    home_audio, like = tmp_path / "audiocaps_audio", tmp_path / "features_beats"
    rng = np.random.default_rng(0)
    home = [("abc", 0, 12.5), ("def", 30, 10.0), ("ghi", 5, 3.0)]
    for y, s, length in home:
        home_audio.mkdir(exist_ok=True)
        soundfile.write(home_audio / f"{y}_{s}.wav", 0.1 * rng.standard_normal(int(44100 * length)), 44100)
    pd.DataFrame([{"youtube_id": y, "start_time": s, "caption": "a sound."} for y, s, _ in home]
                 ).to_csv(tmp_path / "home.csv", index=False)
    stock.main(["--checkpoint", str(checkpoint), "--audio_dir", str(home_audio), "--captions_csv", str(tmp_path / "home.csv"),
                "--output_dir", str(like), "--dataset", "audiocaps", "--split", "test", "--pool", "4"])
    (like / "encoder.txt").write_text("beats tiny_beats.pt pool=4\n")           # as scripts/phoenix_beats.sbatch records it

    clotho_audio = tmp_path / "clotho" / "evaluation"
    clotho_audio.mkdir(parents=True)
    wave = 0.1 * rng.standard_normal(int(44100 * 25.0))
    soundfile.write(clotho_audio / "long clip.wav", wave, 44100)
    pd.DataFrame([{"file_name": "long clip.wav", "caption": "a sound."}]).to_csv(tmp_path / "test.csv", index=False)
    args = ["--like", str(like), "--audio_dir", str(clotho_audio), "--captions_csv", str(tmp_path / "test.csv"),
            "--split", "test", "--variant", "windows", "--check_audio_dir", str(home_audio),
            "--check_csv", str(tmp_path / "home.csv"), "--check", "3", "--device", "cpu", "--num_workers", "2"]
    out = tmp_path / "features_clotho_windows"
    clotho_features.main(["--checkpoint", str(checkpoint), "--output_dir", str(out), *args])
    assert "encoder check: 3 of 3 clips encoded again match" in capsys.readouterr().out
    with h5py.File(like / "audiocaps_test.hdf5", "r") as f:
        per_window = f["abc_0"].shape
    with h5py.File(out / "clotho_test.hdf5", "r") as f:
        got = f["long clip"][()]
    assert got.shape == (3 * per_window[0], per_window[1])
    # Each window is encoded as a 10 s training clip is: the same vectors the encoder gives that piece alone.
    model, _ = stock.load_beats(str(checkpoint))
    encoder = stock.BEATsEncoder(model, "cpu", pool=4)
    pieces = clotho_features.load_windows(str(clotho_audio / "long clip.wav"), "windows")
    for i, piece in enumerate(pieces):
        alone = encoder([piece])[0][0]
        assert np.allclose(got[i * per_window[0]:(i + 1) * per_window[0]], alone, atol=1e-5)

    # Other weights under the same file name: the name passes, the check does not.
    other = tiny_beats(tmp_path / "elsewhere" / "tiny_beats.pt", seed=1)
    with pytest.raises(SystemExit, match="encoder check failed: 3 of 3 clips encoded again differ"):
        clotho_features.main(["--checkpoint", str(other), "--output_dir", str(tmp_path / "features_other"), *args])
    assert not (tmp_path / "features_other").exists()


# ---------- decoding another dataset ----------

CLOTHO_CLIPS = {"rain on roof.wav": ["rain falls on a roof while wind blows.", "a heavy rain falls."],
                "old door.wav": ["a door closes.", "a door creaks then closes slowly."],
                "bird, song.wav": ["birds chirp nearby.", "birds sing as wind blows through the trees."]}


@pytest.fixture
def clotho(world, tmp_path):
    """Clotho-like captions and features for the tiny captioner: one clip of one window, two of three."""
    (world["feats"] / "encoder.txt").write_text("beats BEATs_x.pt pool=4\n")      # as the feature job records it
    data, feats = tmp_path / "clotho", tmp_path / "features_clotho_windows"
    data.mkdir()
    feats.mkdir()
    pd.DataFrame([{"file_name": name, "caption": c} for name, refs in CLOTHO_CLIPS.items() for c in refs]
                 ).to_csv(data / "test.csv", index=False)
    rng = np.random.default_rng(5)
    with h5py.File(feats / "clotho_test.hdf5", "w") as f:
        for name, n in zip(CLOTHO_CLIPS, (1, 3, 3)):
            f.create_dataset(Path(name).stem, data=(3 * rng.standard_normal((n * ENC_LEN, HIDDEN))).astype(np.float32))
    (feats / "features.txt").write_text("beats BEATs_x.pt pool=4 variant=windows dataset=clotho\n")
    return {"csv": data / "test.csv", "feats": feats}


def copy_run(world, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(world["run"], run)
    return run


def decode_clotho(run, world, clotho, *extra, out=None, score=False):
    out = out or run / "style_prior_clotho_windows"
    decode.main(["--run", str(run), "--sets", f"evaluation:{clotho['csv']}:test", "--dataset", "clotho",
                 "--dataset_feat_dir", str(clotho["feats"]), "--home_check", world["sets"][0],
                 "--output_dir", str(out), "--device", "cpu", *([] if score else ["--no_score"]), *extra])
    return out


def test_a_run_decodes_clips_of_another_dataset(world, style_lms, clotho, tmp_path, clean_env, capsys):
    run = copy_run(world, tmp_path)
    out = decode_clotho(run, world, clotho, "--target_lm", style_lms["long"], "--prior", "lm",
                        "--prior_lm", style_lms["all"], "--a", "0.3", "--b", "0.3", "--eos_bias", "-2")
    printed = capsys.readouterr().out
    assert "home check: plain decoding of the run's own val set" in printed
    assert "val: plain decoding reproduces the run's own captions for 3 of 3 clips" in printed
    assert "cannot be verified" not in printed                       # nothing is waved through
    assert json.loads((out / "home_check.json").read_text())["clips"] == 3
    base = json.loads((out / "base" / "preds_evaluation.json").read_text())
    assert set(base) == {"rain on roof", "old door", "bird, song"}
    assert base["old door"]["references"] == CLOTHO_CLIPS["old door.wav"]
    assert all(set(v) == {"references", "prediction", "raw_prediction", "stop_reason", "cut_by_postprocessing"}
               for v in base.values())
    for path in ("length/preds_evaluation_eos-2.json", "mask/preds_evaluation_alpha0.1.json",
                 "long/lm/preds_evaluation_a0.3_b0.3.json"):
        assert set(json.loads((out / path).read_text())) == set(base)
    record = (out / "inputs.txt").read_text().splitlines()
    assert "DATASET=clotho" in record and f"DATASET_FEAT_DIR={clotho['feats']}" in record
    assert "DATASET_FEATURES=beats BEATs_x.pt pool=4 variant=windows dataset=clotho" in record
    assert f"HOME_CHECK={world['sets'][0]}" in record and f"SET_evaluation={clotho['csv']}:test" in record
    assert not (run / "style_prior").exists()                        # the run's own results folder is untouched

    # A second pass decodes nothing, the home check included.
    decode_clotho(run, world, clotho, "--target_lm", style_lms["long"], "--prior", "lm",
                  "--prior_lm", style_lms["all"], "--a", "0.3", "--b", "0.3", "--eos_bias", "-2")
    again = capsys.readouterr().out
    assert "skip the home check on val (done)" in again and "clips in" not in again


def test_the_captioner_reads_all_the_windows(world, clotho, tmp_path, clean_env):
    """Features of three windows are not cut to the length the run was trained on."""
    run = copy_run(world, tmp_path)
    whole = json.loads((decode_clotho(run, world, clotho) / "base" / "preds_evaluation.json").read_text())
    first = tmp_path / "features_clotho_first10"
    first.mkdir()
    (first / "features.txt").write_text("beats BEATs_x.pt pool=4 variant=first10 dataset=clotho\n")
    with h5py.File(clotho["feats"] / "clotho_test.hdf5", "r") as a, h5py.File(first / "clotho_test.hdf5", "w") as b:
        for clip in a:
            b.create_dataset(clip, data=a[clip][:ENC_LEN])
    cut = json.loads((decode_clotho(run, world, {**clotho, "feats": first}, out=run / "style_prior_clotho_first10")
                      / "base" / "preds_evaluation.json").read_text())
    assert whole["rain on roof"]["prediction"] == cut["rain on roof"]["prediction"]      # one window either way
    assert any(whole[c]["prediction"] != cut[c]["prediction"] for c in ("old door", "bird, song"))


def test_the_home_check_stops_it_before_the_other_dataset_is_decoded(world, clotho, tmp_path, clean_env):
    run = copy_run(world, tmp_path)
    own = json.loads((run / "preds_val.json").read_text())
    own[next(iter(own))]["prediction"] = "something the run never wrote"
    (run / "preds_val.json").write_text(json.dumps(own))
    with pytest.raises(SystemExit, match="STOPPED: plain decoding does not give the run's own captions for val"):
        decode_clotho(run, world, clotho)
    out = run / "style_prior_clotho_windows"
    assert not (out / "home_check.json").exists() and not (out / "base").exists()


def test_what_another_dataset_needs(world, clotho, tmp_path, clean_env, monkeypatch):
    run = copy_run(world, tmp_path)
    base = ["--run", str(run), "--sets", f"evaluation:{clotho['csv']}:test", "--no_score", "--device", "cpu"]
    given = {"--dataset_feat_dir": str(clotho["feats"]), "--home_check": world["sets"][0],
             "--output_dir": str(run / "style_prior_clotho")}
    for left_out in given:
        rest = [x for option, value in given.items() if option != left_out for x in (option, value)]
        with pytest.raises(SystemExit, match=f"it needs {left_out}"):
            decode.main([*base, "--dataset", "clotho", *rest])
    everything = [x for pair in given.items() for x in pair]
    with pytest.raises(SystemExit, match="go with a --dataset other than the run's own"):
        decode.main(["--run", str(run), "--sets", *world["sets"], "--no_score", "--device", "cpu",
                     "--home_check", world["sets"][0]])
    with pytest.raises(SystemExit, match="its own --output_dir"):
        decode.main([*base, "--dataset", "clotho", *everything[:4], "--output_dir", str(run / "style_prior")])
    with pytest.raises(SystemExit, match="has no preds_test9.json"):
        decode.main([*base, "--dataset", "clotho", *everything[:2], "--home_check",
                     f"test9:{world['data'] / 'test.csv'}:test", *everything[4:]])
    with pytest.raises(SystemExit, match="missing .*clotho_val.hdf5"):
        decode.main(["--run", str(run), "--sets", f"validation:{clotho['csv']}:val", "--no_score", "--device", "cpu",
                     "--dataset", "clotho", *everything])
    # A clip of the caption file without features is an error, not a shorter evaluation set.
    with h5py.File(clotho["feats"] / "clotho_test.hdf5", "a") as f:
        del f["old door"]
    with pytest.raises(SystemExit, match="1 clips of .* have no features .* e.g. old door"):
        decode.main([*base, "--dataset", "clotho", *everything])
    (clotho["feats"] / "features.txt").unlink()
    with pytest.raises(SystemExit, match="has no features.txt"):
        decode.main([*base, "--dataset", "clotho", *everything])


def test_features_made_with_another_encoder_are_refused(world, clotho, tmp_path, clean_env):
    run = copy_run(world, tmp_path)
    for line in ("beats BEATs_other.pt pool=4 variant=windows dataset=clotho",
                 "beats BEATs_x.pt pool=1 variant=windows dataset=clotho",
                 "beats BEATs_x.pt pool=4 layers=4,8,12 variant=windows dataset=clotho"):
        (clotho["feats"] / "features.txt").write_text(line + "\n")
        with pytest.raises(SystemExit, match="but the run was trained on features made with 'beats BEATs_x.pt pool=4'"):
            decode_clotho(run, world, clotho)
    (clotho["feats"] / "features.txt").write_text("beats BEATs_x.pt pool=4 variant=windows dataset=clotho\n")
    (world["feats"] / "encoder.txt").unlink()
    try:
        with pytest.raises(SystemExit, match="has no encoder.txt, so it cannot be told"):
            decode_clotho(run, world, clotho)
    finally:
        (world["feats"] / "encoder.txt").write_text("beats BEATs_x.pt pool=4\n")
    assert not (run / "style_prior_clotho_windows").exists()


def test_runs_with_labels_are_not_taken(world, clotho, tmp_path, clean_env, monkeypatch):
    """Runs with retrieval are taken with their caches (test_stage3.py); runs with sound labels are not."""
    run = copy_run(world, tmp_path)
    real = decode.Captioner.__init__

    def with_labels(self, *args, **kwargs):
        real(self, *args, **kwargs)
        self.labels_k = 5
    monkeypatch.setattr(decode.Captioner, "__init__", with_labels)
    with pytest.raises(SystemExit, match="trained with sound labels in its prompt"):
        decode_clotho(run, world, clotho)
    assert not (run / "style_prior_clotho_windows").exists()


def test_the_record_of_a_runs_own_dataset_is_unchanged(world):
    from style_prior import run_settings
    inputs = run_settings.resolve(str(world["run"]), scratch=str(world["scratch"]))
    record = decode.inputs_record(inputs, decode.parse_sets(world["sets"]))
    assert record.splitlines()[:4] == [f"FEAT_DIR={world['feats']}", f"CACHE_DIR={world['feats']}", "LABELS_DIR=",
                                       f"TRAIN_CSV={world['data'] / 'train.csv'}"]
    assert "DATASET" not in record and "HOME_CHECK" not in record


@pytest.mark.skipif(shutil.which("java") is None, reason="scoring needs Java")
def test_the_tables_read_the_other_datasets_folder(world, style_lms, clotho, tmp_path, clean_env):
    run = copy_run(world, tmp_path)
    out = decode_clotho(run, world, clotho, "--target_lm", style_lms["long"], "--prior", "lm",
                        "--prior_lm", style_lms["all"], "--a", "0.3", "--b", "0.3", "--eos_bias", "-2", "2", score=True)
    text = summarize.table(str(run), str(out))
    labels = [line.split("|")[0].strip() for line in text.splitlines()[3:]]
    assert labels == ["plain decoding", "length control, eos -2", "length control, eos +2",
                      "allowed tokens only, alpha=0.1", "long LM, prior lm, a=0.3 b=0.3"]
    assert [cell.strip() for cell in text.splitlines()[1].split("|")[1:]] == ["evaluation"]
    record = by_style.analyse(str(run), str(out), resamples=200)
    assert list(record["sets"]) == ["evaluation"]
    rows = record["sets"]["evaluation"]["groups"]["all"]["rows"]
    assert [r["label"] for r in rows] == labels and all("change_interval" in r for r in rows[1:])


def test_run_settings_prints_the_features_folder(world, capsys):
    from style_prior import run_settings
    run_settings.main(["--run", str(world["run"]), "--show", "feat_dir", "--scratch", str(world["scratch"])])
    assert capsys.readouterr().out.strip() == str(world["feats"])
    run_settings.main(["--run", str(world["run"])])
    assert capsys.readouterr().out.strip() == str(world["data"] / "train.csv")


def test_the_lm_stage_of_the_job_script(world, style_lms, tmp_path):
    """The Slurm stage itself, on the tiny run: caption files, the language
    model next to the others, and the table of how well each fits."""
    repo = Path(__file__).resolve().parent.parent.parent
    style_dir = tmp_path / "style_prior"
    shutil.copytree(world["scratch"] / "style_prior", style_dir)
    env = dict(os.environ, STAGE="lm", RUN_DIR=str(world["run"]), SCRATCH_RECAP=str(world["scratch"]),
               STYLE_DIR=str(style_dir), CLOTHO_DIR=str(write_clotho(tmp_path / "downloads")),
               CLOTHO_DATA=str(tmp_path / "clotho"), CHECK_CSV=str(world["data"] / "test.csv"),
               BASE_LM=world["gpt2"], LM_EPOCHS="1", SKIP_CONDA="1", ALLOW_CPU="1", HF_HOME=str(tmp_path / "hf"))
    for name in ("DRY_RUN", "COMPARE_LMS", "SLURM_JOB_ID"):
        env.pop(name, None)
    result = subprocess.run(["bash", str(repo / "style_prior" / "phoenix_clotho.sbatch")], env=env, cwd=repo,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert json.loads((style_dir / "lms" / "clotho" / "style_lm.json").read_text())["set"] == "clotho"
    assert json.loads((tmp_path / "clotho" / "clotho.json").read_text())[0] == "rain falls on a tin roof."
    table = (style_dir / "perplexity_clotho.txt").read_text()
    assert table.splitlines()[1].split() == ["style", "LM", "audiocaps_test", "clotho_val", "clotho_eval"]
    assert [line.split()[0] for line in table.splitlines()[2:5]] == ["clotho", "all", "long"]
    # A second pass keeps the model.
    again = subprocess.run(["bash", str(repo / "style_prior" / "phoenix_clotho.sbatch")], env=env, cwd=repo,
                           capture_output=True, text=True)
    assert again.returncode == 0 and "language model clotho: kept" in again.stdout


@pytest.mark.skipif(shutil.which("java") is None, reason="scoring needs Java")
def test_the_decode_stage_of_the_job_script_on_another_dataset(world, style_lms, clotho, tmp_path):
    """The Slurm decode stage as submit.sh clotho-decode sets it up: the grid
    with both tables, then plain decoding only in a folder of its own."""
    repo = Path(__file__).resolve().parent.parent.parent
    run = copy_run(world, tmp_path)
    base = dict(os.environ, STAGE="decode", RUN_DIR=str(run), SCRATCH_RECAP=str(world["scratch"]),
                STYLE_DIR=str(world["scratch"] / "style_prior"), DATASET="clotho",
                DATASET_FEAT_DIR=str(clotho["feats"]), HOME_CHECK=world["sets"][0],
                EVAL_SETS=f"evaluation:{clotho['csv']}:test", PRIOR_LM="all", A="0.3", B="0.3",
                SKIP_CONDA="1", ALLOW_CPU="1", HF_HOME=str(tmp_path / "hf"))
    for name in ("DRY_RUN", "SLURM_JOB_ID", "BY_STYLE", "DECODE_OUT", "TARGETS", "PRIORS", "EOS_BIAS", "ALPHA",
                 "DECODE_FEAT_DIR", "DECODE_CACHE_DIR", "DECODE_LABELS_DIR", "DECODE_TRAIN_CSV"):
        base.pop(name, None)
    script = ["bash", str(repo / "style_prior" / "phoenix_style_prior.sbatch")]

    grid = run / "style_prior_clotho_windows"
    result = subprocess.run(script, env=dict(base, DECODE_OUT=str(grid), TARGETS="long", PRIORS="lm",
                                             EOS_BIAS="-2 2", BY_STYLE="1"),
                            cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "val: plain decoding reproduces the run's own captions for 3 of 3 clips" in result.stdout
    summary = (grid / "summary.txt").read_text()
    assert [line.split("|")[0].strip() for line in summary.splitlines()[3:]] == [
        "plain decoding", "length control, eos -2", "length control, eos +2", "allowed tokens only, alpha=0.1",
        "long LM, prior lm, a=0.3 b=0.3"]
    table = (grid / "by_style.txt").read_text()
    assert "evaluation, all clips: 3 of 3" in table and "long LM, prior lm, a=0.3 b=0.3" in table
    assert not (run / "style_prior").exists()

    plain = run / "style_prior_clotho_windows_val"
    result = subprocess.run(script, env=dict(base, DECODE_OUT=str(plain), TARGETS="", PRIORS="", EOS_BIAS=""),
                            cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "targets: none  priors: none" in result.stdout and "no target LM given" in result.stdout
    assert sorted(p.name for p in plain.iterdir()) == ["base", "home_check.json", "inputs.txt", "summary.txt"]
    assert (plain / "summary.txt").read_text().splitlines()[3].startswith("plain decoding")


@pytest.mark.skipif(shutil.which("java") is None, reason="scoring needs Java")
def test_tuning_on_validation_then_confirming_on_evaluation_through_the_job_script(world, style_lms, clotho, tmp_path):
    """Stage 2 end to end on the tiny run, as submit.sh sets the jobs up: the
    grid on validation, the pick, then the confirming job on evaluation. The
    FENSE models are not there (and the hub is switched off), so the job has
    to finish its CIDEr tables and still end as failed."""
    from style_prior import tune
    repo = Path(__file__).resolve().parent.parent.parent
    run = copy_run(world, tmp_path)
    # Validation clips of the other dataset: the evaluation clips under other names, other features.
    val_csv = clotho["csv"].with_name("val.csv")
    frame = pd.read_csv(clotho["csv"])
    frame["file_name"] = "v_" + frame["file_name"]
    frame.to_csv(val_csv, index=False)
    rng = np.random.default_rng(6)
    with h5py.File(clotho["feats"] / "clotho_val.hdf5", "w") as f:
        for name in dict.fromkeys(frame["file_name"]):
            f.create_dataset(Path(name).stem, data=(3 * rng.standard_normal((2 * ENC_LEN, HIDDEN))).astype(np.float32))
    base = dict(os.environ, RUN_DIR=str(run), SCRATCH_RECAP=str(world["scratch"]),
                STYLE_DIR=str(world["scratch"] / "style_prior"), DATASET="clotho",
                DATASET_FEAT_DIR=str(clotho["feats"]), HOME_CHECK=world["sets"][0], PRIOR_LM="all",
                SKIP_CONDA="1", ALLOW_CPU="1", HF_HOME=str(tmp_path / "hf"), HF_HUB_OFFLINE="1",
                FENSE_DIR=str(tmp_path / "no_fense_models"))
    for name in ("DRY_RUN", "SLURM_JOB_ID", "BY_STYLE", "DECODE_OUT", "TARGETS", "PRIORS", "EOS_BIAS", "ALPHA", "A", "B",
                 "PUSH", "TUNED", "DECODE_FEAT_DIR", "DECODE_CACHE_DIR", "DECODE_LABELS_DIR", "DECODE_TRAIN_CSV"):
        base.pop(name, None)
    script = ["bash", str(repo / "style_prior" / "phoenix_style_prior.sbatch")]

    # 1. The grid on validation.
    val_out = run / "style_prior_clotho_windows_val"
    result = subprocess.run(script, env=dict(base, STAGE="decode", DECODE_OUT=str(val_out), TARGETS="long",
                                             EVAL_SETS=f"validation:{val_csv}:val", PRIORS="none lm", A="0.3",
                                             B="0.5 2", PUSH="0 -3", EOS_BIAS="-3"),
                            cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "push: 0 -3" in result.stdout
    labels = [line.split("|")[0].strip() for line in (val_out / "summary.txt").read_text().splitlines()[3:]]
    assert labels == ["plain decoding", "length control, eos -3", "allowed tokens only, alpha=0.1",
                      "long LM, prior none, a=0 b=0.5", "long LM, prior none, a=0 b=0.5 push=-3",
                      "long LM, prior none, a=0 b=2", "long LM, prior none, a=0 b=2 push=-3",
                      "long LM, prior lm, a=0.3 b=0.5", "long LM, prior lm, a=0.3 b=0.5 push=-3",
                      "long LM, prior lm, a=0.3 b=2", "long LM, prior lm, a=0.3 b=2 push=-3"]

    # 2. The pick.
    tuned = tmp_path / "tuned.json"
    tune.main([str(val_out), "--output", str(tuned), "--untuned", "lm:0.3:0.5"])
    record = json.loads(tuned.read_text())
    picked = {(f["prior"], f["a"], f["b"], f["push"]) for f in record["picks"].values()}
    # On three clips of noise the length control's best point is whatever it is. Make it one the
    # confirming job is not told to decode, so the job has to take it from the picks.
    record["length"]["eos_bias"] = -3.0
    tuned.write_text(json.dumps(record))

    # 3. The picks on evaluation: nothing else of the grid is decoded there.
    out = run / "style_prior_clotho_windows"
    confirm_env = dict(base, STAGE="confirm", DECODE_OUT=str(out), EVAL_SETS=f"evaluation:{clotho['csv']}:test",
                       TUNED=str(tuned), EOS_BIAS="-1", BY_STYLE="1")
    result = subprocess.run(script, env=confirm_env, cwd=repo, capture_output=True, text=True)
    assert result.stdout.count("=== picked: long LM") == len(picked)
    fused = sorted(str(p.relative_to(out)) for p in (out / "long").rglob("preds_evaluation_*.json"))
    assert fused == sorted(f"long/{prior}/preds_evaluation_{decode.fusion_stem(a, b, push)}.json"
                           for prior, a, b, push in picked)
    # The length control: what the job was told, and the tuned point whatever it was told.
    assert sorted(p.name for p in (out / "length").glob("preds_*.json")) == [
        "preds_evaluation_eos-1.json", "preds_evaluation_eos-3.json"]
    text = (out / "confirm.txt").read_text()
    assert "<- tuned length control" in [l[l.index("<-"):] for l in text.splitlines() if l.startswith("length control, eos -3")]
    assert "<- tuned" in text and "CIDEr of the tuned fusion, minus" in text and "the rule on this run" in text
    assert "FENSE: not scored for every setting here" in text
    assert (out / "summary.txt").is_file() and (out / "by_style.txt").is_file()
    # FENSE could not run: the job says so and does not pass for a finished one.
    assert result.returncode == 1 and "could not be downloaded here" in result.stderr
    assert result.stdout.splitlines()[-1].startswith("=== done, but FENSE failed")

    # A second pass decodes nothing.
    again = subprocess.run(script, env=confirm_env, cwd=repo, capture_output=True, text=True)
    assert "clips in" not in again.stdout and again.returncode == 1
    assert (out / "confirm.txt").read_text() == text

    # The FENSE stage alone stops the same way, with what to run.
    alone = subprocess.run(script, env=dict(base, STAGE="fense", DECODE_OUT=str(out)), cwd=repo,
                           capture_output=True, text=True)
    assert alone.returncode != 0 and "python -m style_prior.fense --download --models_dir" in alone.stderr

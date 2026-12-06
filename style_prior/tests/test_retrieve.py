"""style_prior/retrieve.py: the caches the retrieval captioners are decoded with on Clotho.

The real encoders need downloads; here a stand-in retriever turns each clip's
audio file and each caption into a fixed vector, so what is retrieved is known.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from style_prior import retrieve

DIM = 8


def vec(text: str) -> np.ndarray:
    """A fixed vector per word set: captions sharing words point the same way."""
    v = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().replace(".", " ").split():
        v[sum(map(ord, word)) % DIM] += 1.0
    return v + 1e-3


class StandIn:
    """Audio: the vector of the caption written next to the clip as <file>.txt (what it 'sounds like')."""
    rule = "stand-in"

    def __init__(self, identity="stand-in v1"):
        self.identity = identity
        self.audio_calls = self.text_calls = 0

    def audio(self, paths):
        self.audio_calls += 1
        return np.stack([vec(Path(p + ".txt").read_text()) for p in paths])

    def text(self, captions):
        self.text_calls += 1
        return np.stack([vec(c) for c in captions])


def wav(path: Path, sounds_like: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(1600, dtype=np.float32), 16000)
    Path(str(path) + ".txt").write_text(sounds_like)


@pytest.fixture
def stand_in(monkeypatch):
    made = {}

    def factory(args):
        made.setdefault(args.retriever, StandIn("stand-in " + args.retriever))
        return made[args.retriever]
    monkeypatch.setattr(retrieve, "make_retriever", factory)
    return made


@pytest.fixture
def world(tmp_path):
    """AudioCaps-like paper split and Clotho-like files, with audio that 'sounds like' a caption."""
    ac_audio, data = tmp_path / "ac_audio", tmp_path / "paper_split"
    data.mkdir()
    train = {"tr0_0": "a dog barks loudly.", "tr1_0": "rain falls on a roof.", "tr2_0": "a car engine idles.",
             "tr3_0": "birds chirp in trees.", "tr4_0": "a man speaks.", "tr5_0": "video unavailable"}
    val = {"va0_0": "a dog barks.", "va1_0": "rain falls."}
    test = {"te0_0": "a car engine idles.", "te1_0": "birds chirp."}
    for name, clips in (("train", train), ("val", val), ("test", test)):
        rows = [{"youtube_id": c.rsplit("_", 1)[0], "start_time": 0, "caption": cap} for c, cap in clips.items()]
        pd.DataFrame(rows).to_csv(data / f"{name}.csv", index=False)
        for clip, cap in clips.items():
            wav(ac_audio / f"{clip}.wav", cap)
    clotho, cl_val, cl_test = tmp_path / "clotho", tmp_path / "cl_val", tmp_path / "cl_test"
    clotho.mkdir()
    pd.DataFrame([{"file_name": "a.wav", "caption": "rain falls on a roof."},
                  {"file_name": "a.wav", "caption": "heavy rain falls."},
                  {"file_name": "b.wav", "caption": "a dog barks loudly."},
                  {"file_name": "b.wav", "caption": "dog barks."}]).to_csv(clotho / "train.csv", index=False)
    for split, folder, clips in (("val", cl_val, {"v one.wav": "rain falls.", "v2.wav": "a dog barks."}),
                                 ("test", cl_test, {"t1.wav": "a dog barks loudly.", "t, 2.wav": "heavy rain."})):
        pd.DataFrame([{"file_name": f, "caption": c} for f, c in clips.items() for _ in range(2)]
                     ).to_csv(clotho / f"{split}.csv", index=False)
        for f, c in clips.items():
            wav(folder / f, c)
    return {"ac_audio": ac_audio, "data": data, "clotho": clotho, "cl_val": cl_val, "cl_test": cl_test,
            "root": tmp_path}


def laion_caches(world, folder: Path, stand: StandIn) -> Path:
    """The training-time caches, as the main project would have built them with this encoder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "clap.txt").write_text(stand.identity + "\n")
    ds_ids, ds_caps = retrieve.datastore(str(world["data"] / "train.csv"), "audiocaps")
    d = stand.text(ds_caps)
    for split in ("train", "val", "test"):
        ids, paths = retrieve.queries(str(world["data"] / f"{split}.csv"), "audiocaps", str(world["ac_audio"]), True)
        cache = retrieve.make_cache(ids, stand.audio(paths), ds_ids, ds_caps, d, "train" if split == "train" else "eval")
        (folder / f"retrieved_top4_{split}.json").write_text(json.dumps(cache))
    return folder


# ---------- pieces ----------

def test_queries_and_datastores_are_listed_as_the_main_project_lists_them(world):
    ids, paths = retrieve.queries(str(world["clotho"] / "test.csv"), "clotho", str(world["cl_test"]), True)
    assert ids == ["t1", "t, 2"] and paths == [str(world["cl_test"] / "t1.wav"), str(world["cl_test"] / "t, 2.wav")]
    ids, _ = retrieve.queries(str(world["data"] / "val.csv"), "audiocaps", str(world["ac_audio"]), True)
    assert ids == ["va0_0", "va1_0"]
    ds_ids, caps = retrieve.datastore(str(world["data"] / "train.csv"), "audiocaps")
    assert "video unavailable" not in caps and len(caps) == 5 and ds_ids[0] == "tr0_0"      # placeholders dropped
    (world["cl_test"] / "t1.wav").unlink()
    with pytest.raises(SystemExit, match="1 of 2 clips of .* have no audio .*t1.wav"):
        retrieve.queries(str(world["clotho"] / "test.csv"), "clotho", str(world["cl_test"]), True)
    ids, _ = retrieve.queries(str(world["clotho"] / "test.csv"), "clotho", str(world["cl_test"]), False)
    assert ids == ["t, 2"]


def test_make_cache_guards_leakage_and_excludes_a_clips_own_caption(world):
    stand = StandIn()
    ds_ids, caps = retrieve.datastore(str(world["data"] / "train.csv"), "audiocaps")
    d = stand.text(caps)
    ids, paths = retrieve.queries(str(world["data"] / "train.csv"), "audiocaps", str(world["ac_audio"]), True)
    q = stand.audio(paths)
    with pytest.raises(SystemExit, match="also in the datastore"):
        retrieve.make_cache(ids, q, ds_ids, caps, d, "eval")
    cache = retrieve.make_cache(ids, q, ds_ids, caps, d, "train")
    assert all(len(v) == 4 for v in cache.values())
    assert "a dog barks loudly." not in cache["tr0_0"]                  # its own caption is not retrieved
    ids_t, paths_t = retrieve.queries(str(world["data"] / "test.csv"), "audiocaps", str(world["ac_audio"]), True)
    with pytest.raises(SystemExit, match="should be the datastore's own clips"):
        retrieve.make_cache(ids_t, stand.audio(paths_t), ds_ids, caps, d, "train")
    assert retrieve.make_cache(ids_t, stand.audio(paths_t), ds_ids, caps, d, "eval")["te0_0"][0] == "a car engine idles."


def test_claim_folder(tmp_path):
    retrieve.claim_folder(tmp_path / "a", "laion/clap-htsat-unfused")
    retrieve.claim_folder(tmp_path / "a", "laion/clap-htsat-unfused")          # the same: fine
    with pytest.raises(SystemExit, match="holds caches of another retriever"):
        retrieve.claim_folder(tmp_path / "a", "drcap-clap sha256=x")
    (tmp_path / "f").mkdir()
    (tmp_path / "f" / "clap.txt").write_text("laion/clap-htsat-unfused\n")
    with pytest.raises(SystemExit, match="is a features folder"):
        retrieve.claim_folder(tmp_path / "f", "laion/clap-htsat-unfused")
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "retrieved_top4_val.json").write_text("{}")
    with pytest.raises(SystemExit, match="no retriever.txt"):
        retrieve.claim_folder(tmp_path / "g", "x")
    assert retrieve.retriever_of(str(tmp_path / "a")) == "laion/clap-htsat-unfused"
    assert retrieve.retriever_of(str(tmp_path / "f")) == "laion/clap-htsat-unfused"
    assert retrieve.retriever_of(str(tmp_path / "g")) is None


def test_embeddings_are_kept_for_the_same_inputs_only(world, tmp_path):
    stand = StandIn()
    csv = str(world["clotho"] / "train.csv")
    caps = ["rain falls.", "a dog barks."]
    first = retrieve.text_embeddings(tmp_path, "ds-x", stand, csv, caps)
    again = retrieve.text_embeddings(tmp_path, "ds-x", stand, csv, caps)
    assert stand.text_calls == 1 and np.array_equal(first, again)
    retrieve.text_embeddings(tmp_path, "ds-x", StandIn("another"), csv, caps)
    assert json.loads((tmp_path / "emb" / "ds-x.json").read_text())["retriever"] == "another"


def test_compare_caches():
    stored = {"a": ["x", "y", "z", "w"], "b": ["p", "q", "r", "s"], "c": ["1", "2", "3", "4"]}
    ours = {"a": ["x", "y", "z", "w"], "b": ["p", "r", "q", "s"], "d": ["0"] * 4}
    got = retrieve.compare_caches(ours, stored)
    assert got["clips_compared"] == 2 and got["stored_only"] == 1 and got["recomputed_only"] == 1
    assert got["same_top1"] == 1.0 and got["same_set"] == 1.0 and got["same_list"] == 0.5


def test_recall_counts_as_wavcaps_does():
    audio = np.eye(3, dtype=np.float32)
    text = np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 0, 1], [0, 0.2, 1], [0, 1, 0], [0.1, 1, 0]], dtype=np.float32)
    owner = np.array([0, 0, 2, 2, 1, 1])
    got = retrieve.recall(audio, text, owner, ks=(1, 2))
    assert got["audio_to_caption"] == {"r1": 100.0, "r2": 100.0}
    assert got["caption_to_audio"]["r1"] == 100.0
    swapped = retrieve.recall(audio, text, np.array([1, 1, 2, 2, 0, 0]), ks=(1,))
    assert swapped["audio_to_caption"]["r1"] == pytest.approx(100 / 3)
    assert swapped["caption_to_audio"]["r1"] == pytest.approx(100 / 3)   # captions 2 and 3 find their clip first


LOG = """2024-08-04 at 03:04:24 | Clotho: Audio to caption: r1: 20.86, r5: 48.52, r10: 62.11, r50: 87.85, medr: 6.00
2024-08-04 at 03:04:24 | Clotho: Caption to audio: r1: 18.89, r5: 44.59, r10: 57.49, r50: 83.64, medr: 7.00
2024-08-04 at 06:18:11 | AudioCaps: Audio to caption: r1: 50.20, r5: 82.39, r10: 91.70, r50: 99.80
2024-08-04 at 06:18:28 | Clotho: Caption to audio: r1: 18.56, r5: 44.40, r10: 57.32, r50: 83.31, medr: 7.00
2024-08-04 at 06:18:28 | Clotho: Audio to caption: r1: 23.25, r5: 47.27, r10: 63.25, r50: 87.66, medr: 6.00
"""


def test_the_last_clotho_lines_of_the_log_are_read(tmp_path):
    (tmp_path / "output.txt").write_text(LOG)
    assert retrieve.log_recall(str(tmp_path / "output.txt")) == {
        "audio_to_caption": {"r1": 23.25, "r5": 47.27, "r10": 63.25},
        "caption_to_audio": {"r1": 18.56, "r5": 44.40, "r10": 57.32}}
    (tmp_path / "other.txt").write_text("nothing here\n")
    with pytest.raises(SystemExit, match="no Clotho retrieval lines"):
        retrieve.log_recall(str(tmp_path / "other.txt"))


def test_laion_audio_is_cut_to_the_first_ten_seconds(tmp_path):
    import librosa
    path = tmp_path / "long.wav"
    sf.write(path, np.random.default_rng(0).uniform(-0.5, 0.5, 15 * 48000).astype(np.float32), 48000)
    wave = retrieve.load_laion_audio(str(path))
    full, _ = librosa.load(str(path), sr=48000, mono=True)
    assert wave.shape == (480000,) and np.array_equal(wave, full[:480000])
    short = tmp_path / "short.wav"
    sf.write(short, np.zeros(48000 * 4, dtype=np.float32), 48000)
    assert retrieve.load_laion_audio(str(short)).shape == (48000 * 4,)


# ---------- the commands ----------

def laion_args(world, out, like):
    return ["laion-check", "--out_dir", str(out), "--like_cache_dir", str(like), "--audio_dir", str(world["ac_audio"]),
            "--test_csv", str(world["data"] / "test.csv"), "--train_csv", str(world["data"] / "train.csv")]


def clotho_args(world, retriever, out, *extra):
    return ["clotho", "--retriever", retriever, "--out_dir", str(out), "--clotho_data", str(world["clotho"]),
            "--audio_val", str(world["cl_val"]), "--audio_test", str(world["cl_test"]),
            "--ac_train_csv", str(world["data"] / "train.csv"), *extra]


def test_laion_check_then_clotho_caches(world, monkeypatch, capsys):
    stand = StandIn("laion/clap-htsat-unfused")
    monkeypatch.setattr(retrieve, "LaionRetriever", lambda *a, **k: stand)
    monkeypatch.setattr(retrieve, "make_retriever", lambda args: stand)
    like = laion_caches(world, world["root"] / "features_unfused", stand)
    out = world["root"] / "clotho_retrieval_laion"
    with pytest.raises(SystemExit, match="no passed .*check_laion.json"):
        retrieve.main(clotho_args(world, "laion", out))

    retrieve.main(laion_args(world, out, like))
    check = json.loads((out / "check_laion.json").read_text())
    assert check["passed"] and check["same_top1"] == 1.0 and check["clips_compared"] == 2
    assert (out / "retriever.txt").read_text() == "laion/clap-htsat-unfused\n"

    retrieve.main(clotho_args(world, "laion", out))
    names = sorted(p.name for p in out.glob("retrieved_*.json"))
    assert names == ["retrieved_top4_ds-ac_test.json", "retrieved_top4_ds-ac_val.json",
                     "retrieved_top4_ds-clotho_test.json", "retrieved_top4_ds-clotho_val.json"]
    test_cl = json.loads((out / "retrieved_top4_ds-clotho_test.json").read_text())
    assert set(test_cl) == {"t1", "t, 2"} and len(test_cl["t1"]) == 4
    assert test_cl["t1"][0] == "a dog barks loudly." and test_cl["t, 2"][0] in ("heavy rain falls.", "rain falls on a roof.")
    assert all(c in {"rain falls on a roof.", "heavy rain falls.", "a dog barks loudly.", "dog barks."}
               for caps in test_cl.values() for c in caps)                 # development captions only
    test_ac = json.loads((out / "retrieved_top4_ds-ac_test.json").read_text())
    assert test_ac["t1"][0] == "a dog barks loudly." and "video unavailable" not in sum(test_ac.values(), [])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["retrieved_top4_ds-clotho_val.json"]["datastore"] == str(world["clotho"] / "train.csv")
    assert manifest["retrieved_top4_ds-clotho_val.json"]["retriever"] == "laion/clap-htsat-unfused"

    calls = stand.audio_calls
    retrieve.main(clotho_args(world, "laion", out))                    # a second pass encodes nothing
    assert stand.audio_calls == calls and "retrieved_top4_ds-clotho_test.json: kept" in capsys.readouterr().out


def test_laion_check_stops_when_the_stored_caches_were_made_otherwise(world, monkeypatch):
    stand = StandIn("laion/clap-htsat-unfused")
    monkeypatch.setattr(retrieve, "LaionRetriever", lambda *a, **k: stand)
    like = laion_caches(world, world["root"] / "features_unfused", stand)
    stored = json.loads((like / "retrieved_top4_test.json").read_text())
    (like / "retrieved_top4_test.json").write_text(json.dumps({k: list(reversed(v)) for k, v in stored.items()}))
    out = world["root"] / "clotho_retrieval_laion"
    with pytest.raises(SystemExit, match="does not reproduce the caches the runs were trained with"):
        retrieve.main(laion_args(world, out, like))
    assert not json.loads((out / "check_laion.json").read_text())["passed"]
    (like / "clap.txt").write_text("laion/clap-htsat-fused\n")
    with pytest.raises(SystemExit, match="was made with laion/clap-htsat-fused"):
        retrieve.main(laion_args(world, out, like))


def drcap_check_args(world, out, log):
    return ["drcap-check", "--out_dir", str(out), "--checkpoint", "x.pt", "--text_dir", "t", "--log", str(log),
            "--clotho_csv", str(world["clotho"] / "test.csv"), "--clotho_audio_dir", str(world["cl_test"])]


class StandInDRCap(StandIn):
    def __init__(self, *args, **kwargs):
        super().__init__("drcap-clap sha256=abc")
        self.preprocess_text = True


def write_log(path: Path, a2t: float, t2a: float) -> Path:
    path.write_text(f"x | Clotho: Audio to caption: r1: 50.00, r5: 90.00, r10: {a2t:.2f}, r50: 100.00\n"
                    f"x | Clotho: Caption to audio: r1: 50.00, r5: 90.00, r10: {t2a:.2f}, r50: 100.00\n")
    return path


def test_drcap_check_then_training_and_clotho_caches(world, monkeypatch, capsys):
    monkeypatch.setattr(retrieve, "DRCapRetriever", StandInDRCap)
    out = world["root"] / "clotho_retrieval_drcap"
    # Two test clips, both found at rank 1 by the stand-in: 100% both ways.
    with pytest.raises(SystemExit, match="does not retrieve as its training log says"):
        retrieve.main(drcap_check_args(world, out, write_log(world["root"] / "bad.txt", 60.0, 60.0)))
    retrieve.main(drcap_check_args(world, out, write_log(world["root"] / "log.txt", 98.0, 96.0)))
    check = json.loads((out / "check_drcap.json").read_text())
    assert check["passed"] and check["preprocessed"]["audio_to_caption"]["r10"] == 100.0
    assert "as_written" in check and (out / "retriever.txt").read_text() == "drcap-clap sha256=abc\n"

    like = laion_caches(world, world["root"] / "features_unfused", StandIn("laion/clap-htsat-unfused"))
    feats = world["root"] / "features_drcap"
    common = ["--retriever", "drcap", "--checkpoint", "x.pt", "--text_dir", "t", "--audio_dir", str(world["ac_audio"]),
              "--data_dir", str(world["data"]), "--like_cache_dir", str(like)]
    retrieve.main(["audiocaps", "--out_dir", str(feats), "--check_dir", str(out), *common])
    for split in ("train", "val", "test"):
        cache = json.loads((feats / f"retrieved_top4_{split}.json").read_text())
        assert set(cache) == set(json.loads((like / f"retrieved_top4_{split}.json").read_text()))
    train = json.loads((feats / "retrieved_top4_train.json").read_text())
    assert "a dog barks loudly." not in train["tr0_0"]
    assert (feats / "retriever.txt").read_text() == "drcap-clap sha256=abc\n" and not (feats / "clap.txt").exists()

    retrieve.main(clotho_args(world, "drcap", out, "--checkpoint", "x.pt", "--text_dir", "t"))
    assert (out / "retrieved_top4_ds-clotho_val.json").is_file()

    with pytest.raises(SystemExit, match="is the LAION caches' folder"):
        retrieve.main(["audiocaps", "--out_dir", str(like), "--check_dir", str(out), *common])
    with pytest.raises(SystemExit, match="builds DRCap's"):
        retrieve.main(["audiocaps", "--out_dir", str(feats), "--check_dir", str(out), *common[:1], "laion", *common[2:]])


def test_drcap_training_caches_need_the_clips_of_the_laion_caches(world, monkeypatch):
    monkeypatch.setattr(retrieve, "DRCapRetriever", StandInDRCap)
    out = world["root"] / "clotho_retrieval_drcap"
    retrieve.main(drcap_check_args(world, out, write_log(world["root"] / "log.txt", 100.0, 100.0)))
    like = laion_caches(world, world["root"] / "features_unfused", StandIn("laion/clap-htsat-unfused"))
    (world["ac_audio"] / "va1_0.wav").unlink()                         # one val clip has no audio here
    feats = world["root"] / "features_drcap"
    with pytest.raises(SystemExit, match="val: 1 clips of the LAION caches have no audio here"):
        retrieve.main(["audiocaps", "--retriever", "drcap", "--checkpoint", "x.pt", "--text_dir", "t",
                       "--out_dir", str(feats), "--check_dir", str(out), "--audio_dir", str(world["ac_audio"]),
                       "--data_dir", str(world["data"]), "--like_cache_dir", str(like)])
    assert (feats / "retrieved_top4_train.json").is_file() and not (feats / "retrieved_top4_val.json").exists()


def test_drcap_needs_its_checkpoint_and_text(world):
    with pytest.raises(SystemExit, match="needs --checkpoint"):
        retrieve.main(clotho_args(world, "drcap", world["root"] / "x"))


# ---------- stage 4: captioners trained on Clotho ----------

def reverse_world(world, monkeypatch):
    """A passed DRCap check, Clotho development audio, and the arguments both stage 4 commands share."""
    monkeypatch.setattr(retrieve, "DRCapRetriever", StandInDRCap)
    check = world["root"] / "clotho_retrieval_drcap"
    retrieve.main(drcap_check_args(world, check, write_log(world["root"] / "log.txt", 100.0, 100.0)))
    dev = world["root"] / "cl_dev"
    wav(dev / "a.wav", "rain falls on a roof.")
    wav(dev / "b.wav", "a dog barks loudly.")
    common = ["--retriever", "drcap", "--checkpoint", "x.pt", "--text_dir", "t", "--check_dir", str(check),
              "--clotho_data", str(world["clotho"])]
    return check, dev, common


def test_clotho_training_caches(world, monkeypatch):
    check, dev, common = reverse_world(world, monkeypatch)
    out = world["root"] / "clotho_run_drcap"
    retrieve.main(["clotho-train", "--out_dir", str(out), *common, "--audio_train", str(dev),
                   "--audio_val", str(world["cl_val"]), "--audio_test", str(world["cl_test"])])
    train = json.loads((out / "retrieved_top4_train.json").read_text())
    assert set(train) == {"a", "b"}
    assert train["a"] == ["a dog barks loudly.", "dog barks."]                 # its own two captions left out
    assert not set(train["b"]) & {"a dog barks loudly.", "dog barks."}
    val = json.loads((out / "retrieved_top4_val.json").read_text())
    assert set(val) == {"v one", "v2"} and val["v one"][0] in ("rain falls on a roof.", "heavy rain falls.")
    assert set(json.loads((out / "retrieved_top4_test.json").read_text())) == {"t1", "t, 2"}
    assert (out / "retriever.txt").read_text() == "drcap-clap sha256=abc\n"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["retrieved_top4_train.json"]["datastore"] == str((world["clotho"] / "train.csv").resolve())

    (dev / "b.wav").unlink()
    with pytest.raises(SystemExit, match="1 of 2 clips of .*train.csv have no audio"):
        retrieve.main(["clotho-train", "--out_dir", str(world["root"] / "other"), *common, "--audio_train", str(dev),
                       "--audio_val", str(world["cl_val"]), "--audio_test", str(world["cl_test"])])


def test_audiocaps_caches_for_clotho_runs(world, monkeypatch):
    check, dev, common = reverse_world(world, monkeypatch)
    out = world["root"] / "audiocaps_retrieval_drcap"
    args = ["audiocaps-eval", "--out_dir", str(out), *common, "--audio_dir", str(world["ac_audio"]),
            "--ac_data", str(world["data"]), "--ac_train_csv", str(world["data"] / "train.csv")]
    retrieve.main(args)
    names = sorted(p.name for p in out.glob("retrieved_*.json"))
    assert names == ["retrieved_top4_ds-ac_test.json", "retrieved_top4_ds-ac_val.json",
                     "retrieved_top4_ds-clotho_test.json", "retrieved_top4_ds-clotho_val.json"]
    ac = json.loads((out / "retrieved_top4_ds-ac_val.json").read_text())
    assert set(ac) == {"va0_0", "va1_0"} and ac["va0_0"][0] == "a dog barks loudly."
    assert "video unavailable" not in sum(ac.values(), [])                    # placeholders are not retrievable
    cl = json.loads((out / "retrieved_top4_ds-clotho_test.json").read_text())
    assert cl["te1_0"][0] in ("rain falls on a roof.", "heavy rain falls.", "a dog barks loudly.", "dog barks.")
    assert set(cl) == {"te0_0", "te1_0"}

    # An evaluation clip whose caption is in the datastore: refused.
    leaky = world["root"] / "leaky"
    leaky.mkdir()
    pd.read_csv(world["data"] / "train.csv").head(2).to_csv(leaky / "val.csv", index=False)
    pd.read_csv(world["data"] / "test.csv").to_csv(leaky / "test.csv", index=False)
    with pytest.raises(SystemExit, match="2 query clips are also in the datastore"):
        retrieve.main([*args[:2], str(world["root"] / "x"), *args[3:-4], "--ac_data", str(leaky),
                       "--ac_train_csv", str(world["data"] / "train.csv")])


def test_stage4_caches_need_the_check(world, monkeypatch):
    monkeypatch.setattr(retrieve, "DRCapRetriever", StandInDRCap)
    with pytest.raises(SystemExit, match="no passed .*check_drcap.json"):
        retrieve.main(["clotho-train", "--retriever", "drcap", "--checkpoint", "x.pt", "--text_dir", "t",
                       "--check_dir", str(world["root"] / "nowhere"), "--out_dir", str(world["root"] / "o"),
                       "--clotho_data", str(world["clotho"]), "--audio_train", "d", "--audio_val", "v", "--audio_test", "t"])
    with pytest.raises(SystemExit, match="no passed .*check_laion.json"):
        retrieve.main(["audiocaps-eval", "--retriever", "laion", "--check_dir", str(world["root"] / "nowhere"),
                       "--out_dir", str(world["root"] / "o"), "--clotho_data", str(world["clotho"]),
                       "--audio_dir", str(world["ac_audio"])])


def test_audiocaps_caches_need_every_clip(world, monkeypatch):
    check, dev, common = reverse_world(world, monkeypatch)
    (world["ac_audio"] / "te1_0.wav").unlink()
    with pytest.raises(SystemExit, match="1 of 2 clips of .*test.csv have no audio"):
        retrieve.main(["audiocaps-eval", "--out_dir", str(world["root"] / "ac_r"), *common, "--audio_dir",
                       str(world["ac_audio"]), "--ac_data", str(world["data"]),
                       "--ac_train_csv", str(world["data"] / "train.csv")])

"""Rules of the caption sets."""
import json

import pandas as pd
import pytest

from style_prior import build_style_sets as sets


@pytest.mark.parametrize("caption, short, long", [
    ("a dog barks.", True, False),
    ("one two three four five six seven", True, False),
    ("one two three four five six seven eight", False, False),
    ("a man speaks then stops.", False, False),                       # short, but tells a sequence
    ("a dog barks before rain.", False, False),
    ("rain after wind.", False, False),
    ("a man speaks followed by a dog.", False, True),                 # "followed by" is the long style
    ("A man speaks Followed By a dog.", False, True),
    ("one two three four five six seven eight nine ten eleven", False, True),
    ("one two three four five six seven eight nine ten", False, False),
    ("the lathe hums.", True, False),                                 # "the" inside a word is not "then"
    ("an afternoon breeze.", True, False),
])
def test_rules(caption, short, long):
    assert sets.is_short(caption) is short
    assert sets.is_long(caption) is long


def test_no_caption_is_in_both_style_sets():
    captions = ["a dog barks.", "a man speaks followed by a dog.", "a b c d e f g h i j k l", "x y then z"]
    split = sets.split_styles(captions)
    assert not set(split["short"]) & set(split["long"])
    assert split["all"] == captions


def test_subsample_is_fixed_and_keeps_order():
    captions = [f"caption {i}" for i in range(50)]
    a, b = sets.subsample(captions, 10, seed=0), sets.subsample(captions, 10, seed=0)
    assert a == b and len(a) == 10
    assert a == sorted(a, key=captions.index)
    assert sets.subsample(captions, 10, seed=1) != a
    with pytest.raises(ValueError):
        sets.subsample(captions, 50, seed=0)


def csv(path, rows):
    pd.DataFrame([{"youtube_id": y, "start_time": s, "caption": c} for y, s, c in rows]).to_csv(path, index=False)
    return str(path)


def test_main_writes_the_sets_and_a_record(tmp_path):
    train = csv(tmp_path / "train.csv", [("a", 0, "a dog barks."), ("b", 0, "a man speaks followed by a dog."),
                                         ("c", 0, "video unavailable"), ("d", 0, " rain falls. ")])
    val = csv(tmp_path / "val.csv", [("v", 0, "a cat meows.")])
    out = tmp_path / "sets"
    sets.main(["--train_csv", train, "--holdout_csv", val, "--out_dir", str(out), "--sizes", "1"])
    assert json.loads((out / "all.json").read_text()) == ["a dog barks.", "a man speaks followed by a dog.",
                                                           "rain falls."]
    assert json.loads((out / "short.json").read_text()) == ["a dog barks.", "rain falls."]
    assert json.loads((out / "long.json").read_text()) == ["a man speaks followed by a dog."]
    assert len(json.loads((out / "short_1.json").read_text())) == 1
    assert not (out / "long_1.json").exists()                       # the set is no larger than the sample
    record = json.loads((out / "sets.json").read_text())
    assert record["train_csv"] == train
    assert record["sets"]["short"]["n_captions"] == 2
    assert record["sets"]["long"]["followed_by_rate"] == 1.0


def test_a_training_clip_that_is_also_an_evaluation_clip_stops_it(tmp_path):
    train = csv(tmp_path / "train.csv", [("a", 0, "a dog barks."), ("v", 0, "a cat meows.")])
    val = csv(tmp_path / "val.csv", [("v", 0, "a cat meows.")])
    with pytest.raises(SystemExit, match="evaluation clips"):
        sets.main(["--train_csv", train, "--holdout_csv", val, "--out_dir", str(tmp_path / "sets")])
    assert not (tmp_path / "sets").exists()


def test_an_empty_style_set_stops_it(tmp_path):
    train = csv(tmp_path / "train.csv", [("a", 0, "a dog barks."), ("b", 0, "rain falls.")])
    with pytest.raises(SystemExit, match="'long'"):
        sets.main(["--train_csv", train, "--out_dir", str(tmp_path / "sets")])

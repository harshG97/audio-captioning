"""Copy rates of EnCLAP's captions against both datasets' training captions."""
import json

import pytest

from style_prior import enclap_copies
from style_prior.tests.test_enclap_subset import results


def caption_files(tmp_path):
    d = tmp_path / "captions"
    d.mkdir()
    (d / "audiocaps.json").write_text(json.dumps(["A dog barks 0.", "a dog barks 1", "a dog 5"]))
    (d / "clotho.json").write_text(json.dumps(["a dog 0", "something else"]))
    return d


def test_rates_and_differences(tmp_path):
    out, tuned = results(tmp_path)        # plain: "a dog <i>", tuned: "a dog barks <i>", six clips
    record = enclap_copies.analyse(str(out), str(tuned), str(caption_files(tmp_path)), resamples=200)
    assert record["target"] == "audiocaps" and record["source"] == "clotho"
    rows = {r["label"]: r for r in record["rows"]}
    plain, fused = rows["plain decoding"], rows["audiocaps LM, prior lm, a=0.9 b=1.5 push=1"]
    assert plain["target_copies"] == pytest.approx(1 / 6) and plain["source_copies"] == pytest.approx(1 / 6)
    assert fused["target_copies"] == pytest.approx(2 / 6)       # case and the full stop do not count
    assert fused["source_copies"] == 0 and fused["distinct"] == 1
    d = record["tuned_minus_plain"]["target"]
    assert d["difference"] == pytest.approx(1 / 6) and d["interval"][0] <= d["difference"] <= d["interval"][1]
    text = enclap_copies.table(record)
    assert "audiocaps copies" in text and "a dog" not in text      # rates only, never a caption


def test_distinct_counts_repeated_captions():
    preds = {"x": {"prediction": "a cat"}, "y": {"prediction": "A cat."}, "z": {"prediction": "a dog"}}
    assert list(enclap_copies.distinct(preds)) == [0, 0, 1]


def test_clips_must_match_plain_decoding(tmp_path):
    out, tuned = results(tmp_path)
    path = out / "audiocaps" / "none" / "preds_test_a0_b0.9.json"
    preds = json.loads(path.read_text())
    preds.pop(next(iter(preds)))
    path.write_text(json.dumps(preds))
    with pytest.raises(SystemExit, match="same order"):
        enclap_copies.analyse(str(out), str(tuned), str(caption_files(tmp_path)), resamples=100)


def test_missing_caption_file_stops_it(tmp_path):
    out, tuned = results(tmp_path)
    with pytest.raises(SystemExit, match="caption folder"):
        enclap_copies.analyse(str(out), str(tuned), str(tmp_path / "nowhere"), resamples=100)

"""CIDEr on EnCLAP's own test clips: which clips and references, which settings, and what stops it."""
import json

import pandas as pd
import pytest

from style_prior import by_style, enclap_subset
from style_prior.tests.test_by_style import plain_tokenize


@pytest.fixture(autouse=True)
def no_java(monkeypatch):
    monkeypatch.setattr(by_style, "tokenize", plain_tokenize)


REFS = {f"c{i}": [f"a dog barks {i}", f"dog barking number {i}"] for i in range(6)}


def theirs_csv(tmp_path, clips, refs=None):
    rows = []
    for c in clips:
        caps = (refs or REFS)[c] + [""] * 3
        rows.append({"file_path": f"test/{c}.npy", **{f"caption_{k + 1}": caps[k] for k in range(5)}})
    path = tmp_path / "test_ours.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def put(folder, name, preds):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(preds))


def results(tmp_path, eos=0.0):
    out = tmp_path / "style_prior_audiocaps"
    out.mkdir()
    (out / "inputs.txt").write_text("SET_test=test:data/test.csv\n")
    plain = {c: {"prediction": f"a dog {i}", "references": REFS[c]} for i, c in enumerate(REFS)}
    fused = {c: {"prediction": f"a dog barks {i}", "references": REFS[c]} for i, c in enumerate(REFS)}
    put(out / "base", "preds_test.json", plain)
    put(out / "length", "preds_test_eos2.json", plain)
    put(out / "audiocaps" / "lm", "preds_test_a0.9_b1.5_eos1.json", fused)
    put(out / "audiocaps" / "none", "preds_test_a0_b0.9.json", plain)
    picks = {"target": "audiocaps", "length": {"eos_bias": eos},
             "picks": {"tuned": {"prior": "lm", "a": 0.9, "b": 1.5, "push": 1.0},
                       "no_push": {"prior": "lm", "a": 0.9, "b": 1.5, "push": 1.0},
                       "no_prior": {"prior": "none", "a": 0.0, "b": 0.9, "push": 0.0}}}
    tuned = tmp_path / "tuned.json"
    tuned.write_text(json.dumps(picks))
    return out, tuned


def test_their_clips_in_their_order_with_their_references(tmp_path):
    got = enclap_subset.their_clips(theirs_csv(tmp_path, ["c3", "c1"]))
    assert list(got) == ["c3", "c1"]
    assert got["c3"] == REFS["c3"]


def test_restrict_keeps_their_clips_and_counts_differing_references():
    preds = {c: {"prediction": "x", "references": REFS[c]} for c in REFS}
    theirs = {"c1": [r.upper() + "." for r in REFS["c1"]], "c2": ["something else"]}
    got, differ = enclap_subset.restrict(preds, theirs, "theirs")
    assert list(got) == ["c1", "c2"] and got["c2"]["references"] == ["something else"]
    assert differ == 1                                      # case and full stops do not count
    ours, _ = enclap_subset.restrict(preds, theirs, "ours")
    assert ours["c2"]["references"] == REFS["c2"]


def test_a_missing_clip_stops_it():
    with pytest.raises(SystemExit, match="not in the results"):
        enclap_subset.restrict({"c1": {"prediction": "x", "references": ["y"]}}, {"c1": ["y"], "c9": ["y"]}, "theirs")


def test_rows_and_differences(tmp_path):
    out, tuned = results(tmp_path)
    record = enclap_subset.analyse(str(out), str(tuned), str(theirs_csv(tmp_path, ["c0", "c2", "c4", "c5"])),
                                   resamples=200)
    labels = [r["label"] for r in record["rows"]]
    assert labels == ["plain decoding", "audiocaps LM, prior lm, a=0.9 b=1.5 push=1", "audiocaps LM, prior none, a=0 b=0.9"]
    assert record["clips"] == 4 and record["rows"][0]["full_clips"] == 6
    d = record["tuned_minus"]
    assert d["plain"]["difference"] == d["length"]["difference"] > 0      # eos 0: the control is plain decoding
    assert d["plain"]["interval"][0] <= d["plain"]["difference"] <= d["plain"]["interval"][1]
    text = enclap_subset.table(record)
    assert "<- tuned length control" in text and "<- tuned, best without a push" in text


def test_the_length_control_is_its_own_row_when_it_is_not_plain(tmp_path):
    out, tuned = results(tmp_path, eos=2.0)
    record = enclap_subset.analyse(str(out), str(tuned), str(theirs_csv(tmp_path, list(REFS))), resamples=100)
    assert [r["label"] for r in record["rows"]][:2] == ["plain decoding", "length control, eos +2"]


def test_an_undecoded_pick_stops_it(tmp_path):
    out, tuned = results(tmp_path)
    (out / "audiocaps" / "none" / "preds_test_a0_b0.9.json").unlink()
    with pytest.raises(SystemExit, match="not decoded"):
        enclap_subset.analyse(str(out), str(tuned), str(theirs_csv(tmp_path, list(REFS))), resamples=100)


def test_a_stored_cider_that_does_not_match_stops_it(tmp_path):
    out, tuned = results(tmp_path)
    (out / "base" / "metrics_test.json").write_text(json.dumps({"CIDEr": 9.0, "mean_words": 3.0}))
    with pytest.raises(SystemExit, match="nothing is reported"):
        enclap_subset.analyse(str(out), str(tuned), str(theirs_csv(tmp_path, list(REFS))), resamples=100)


def test_a_stored_cider_that_matches_is_fine(tmp_path):
    out, tuned = results(tmp_path)
    full = json.loads((out / "base" / "preds_test.json").read_text())
    kept = float(by_style.clip_scores(full)[0].mean())
    (out / "base" / "metrics_test.json").write_text(json.dumps({"CIDEr": kept, "mean_words": 3.0}))
    record = enclap_subset.analyse(str(out), str(tuned), str(theirs_csv(tmp_path, list(REFS))), resamples=100)
    assert record["rows"][0]["full_cider"] == pytest.approx(kept)

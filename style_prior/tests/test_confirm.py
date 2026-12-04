"""Reading the picked settings on the evaluation set: which settings are
compared, the paired differences, the rule, and what stops it."""
import json

import numpy as np
import pytest
from pycocoevalcap.cider.cider import Cider

from style_prior import by_style, confirm, fense
from style_prior.tests.test_by_style import captions, plain_tokenize, sounds


@pytest.fixture(autouse=True)
def no_java(monkeypatch):
    monkeypatch.setattr(by_style, "tokenize", plain_tokenize)


def put(folder, name, stem, preds, metrics=True):
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"_{stem}" if stem else ""
    (folder / f"preds_{name}{suffix}.json").write_text(json.dumps(preds))
    if metrics:
        gts, res = plain_tokenize({k: v["references"] for k, v in preds.items()},
                                  {k: [v["prediction"]] for k, v in preds.items()})
        cider, _ = Cider().compute_score(gts, res)
        words = sum(len(v["prediction"].split()) for v in preds.values()) / len(preds)
        (folder / f"metrics_{name}{suffix}.json").write_text(json.dumps({"CIDEr": float(cider), "mean_words": words}))


first, second = (lambda i: sounds(i)[0]), (lambda i: sounds(i)[1])
SETTINGS = {       # (folder, stem): caption of clip i (40 clips; the first 16 have long references)
    ("base", ""): lambda i, style: first(i),
    ("length", "eos-1"): lambda i, style: first(i) + " today",
    ("length", "eos-2"): lambda i, style: first(i) + " followed by here again",
    ("mask", "alpha0.1"): lambda i, style: first(i),
    # The tuned fusion: right on the long-reference clips, plain elsewhere.
    ("clotho/lm", "a0.3_b0.6_eos-1"): lambda i, style: f"{first(i)} followed by {second(i)}" if style == "long" else first(i),
    ("clotho/lm", "a0.3_b0.6"): lambda i, style: f"{first(i)} followed by" if style == "long" else first(i),
    ("clotho/none", "a0_b0.6_eos-1"): lambda i, style: f"{first(i)} followed by {second(i)}" if i < 8 else first(i),
    ("clotho/lm", "a0.3_b0.3"): lambda i, style: first(i) + " take",
    ("clotho/lm", "a0.3_b0.9"): lambda i, style: "silence",          # decoded, but not a pick: not in the tables
}
PICKS = {"tuned": ("lm", 0.3, 0.6, -1.0), "no_push": ("lm", 0.3, 0.6, 0.0), "no_prior": ("none", 0.0, 0.6, -1.0),
         "untuned": ("lm", 0.3, 0.3, 0.0)}


def tuned_file(path, picks=PICKS, eos_bias=-1.0, spec="/clotho/val.csv:val"):
    record = {"made": "2026-12-03 10:00:00", "set": "validation", "set_spec": spec,
              "folders": ["/runs/c_run_s42/style_prior_clotho_first10_val"], "target": "clotho",
              "picks": {name: dict(zip(("prior", "a", "b", "push"), values)) for name, values in picks.items()},
              "length": {"eos_bias": eos_bias}}
    path.write_text(json.dumps(record))
    return str(path)


@pytest.fixture
def results(tmp_path):
    out = tmp_path / "c_run_s42" / "style_prior_clotho_first10"
    out.mkdir(parents=True)
    (out / "inputs.txt").write_text("FEAT_DIR=/f\nDATASET=clotho\nSET_evaluation=/clotho/test.csv:test\nDECODING=x\n")
    for (folder, stem), make in SETTINGS.items():
        put(out / folder, "evaluation", stem, captions(make))
    return out


def cider(out, folder, stem):
    return json.loads((out / folder / f"metrics_evaluation{f'_{stem}' if stem else ''}.json").read_text())["CIDEr"]


def test_paired_is_the_difference_of_means_with_the_clips_drawn_together():
    rng = np.random.default_rng(3)
    n = 300
    a = rng.normal(0.7, 0.3, n)
    b = a - rng.normal(0.05, 0.1, n)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=4000) / n
    result = confirm.paired(a, b, draws)
    difference = a - b
    assert result["difference"] == pytest.approx(difference.mean())
    half = 1.96 * difference.std(ddof=1) / np.sqrt(n)
    assert result["interval"] == pytest.approx([difference.mean() - half, difference.mean() + half], abs=0.15 * half)
    assert confirm.paired(a, a.copy(), draws) == {"difference": 0.0, "interval": [0.0, 0.0]}
    assert confirm.paired(b, a, draws)["difference"] == pytest.approx(-result["difference"])


def test_the_rows_are_plain_decoding_the_length_control_and_the_picks(results, tmp_path):
    record = confirm.analyse(str(results), tuned_file(tmp_path / "tuned.json"), resamples=300)
    rows = record["metrics"]["cider"]["rows"]
    assert [(r["label"], r["roles"]) for r in rows] == [
        ("plain decoding", []), ("length control, eos -2", []), ("length control, eos -1", ["tuned length control"]),
        ("clotho LM, prior lm, a=0.3 b=0.6 push=-1", ["tuned"]), ("clotho LM, prior lm, a=0.3 b=0.6", ["no_push"]),
        ("clotho LM, prior none, a=0 b=0.6 push=-1", ["no_prior"]), ("clotho LM, prior lm, a=0.3 b=0.3", ["untuned"])]
    by_label = {r["label"]: r for r in rows}
    for (folder, stem), label in ((("base", ""), "plain decoding"), (("length", "eos-1"), "length control, eos -1"),
                                  (("clotho/lm", "a0.3_b0.6_eos-1"), "clotho LM, prior lm, a=0.3 b=0.6 push=-1")):
        assert by_label[label]["score"] == pytest.approx(cider(results, folder, stem), abs=1e-9)
    tuned = by_label["clotho LM, prior lm, a=0.3 b=0.6 push=-1"]
    assert tuned["change"] == pytest.approx(cider(results, "clotho/lm", "a0.3_b0.6_eos-1") - cider(results, "base", ""))
    assert "vs_length" in tuned and "vs_length" not in by_label["length control, eos -1"]
    assert record["set"] == "evaluation" and record["n_clips"] == 40 and record["run"] == "c_run_s42"
    assert record["chosen_on"] == "validation" and "fense" not in record["metrics"]


def test_the_tuned_fusion_is_set_against_each_thing_it_has_to_beat(results, tmp_path):
    record = confirm.analyse(str(results), tuned_file(tmp_path / "tuned.json"), resamples=300)
    against = {a["against"]: a for a in record["metrics"]["cider"]["tuned_against"]}
    assert list(against) == ["the tuned length control", "the pick without a prior", "the pick without a length push",
                             "the setting fixed before tuning"]
    tuned = cider(results, "clotho/lm", "a0.3_b0.6_eos-1")
    for name, (folder, stem) in (("the tuned length control", ("length", "eos-1")),
                                 ("the pick without a prior", ("clotho/none", "a0_b0.6_eos-1")),
                                 ("the pick without a length push", ("clotho/lm", "a0.3_b0.6")),
                                 ("the setting fixed before tuning", ("clotho/lm", "a0.3_b0.3"))):
        assert against[name]["difference"] == pytest.approx(tuned - cider(results, folder, stem), abs=1e-9)
        low, high = against[name]["interval"]
        assert low < against[name]["difference"] < high
    assert record["rule"]["gain"] == against["the tuned length control"]["difference"]
    assert record["rule"]["interval"] == against["the tuned length control"]["interval"]


def test_picks_that_are_one_setting_make_one_row_and_no_comparison_with_itself(results, tmp_path):
    picks = {**PICKS, "no_push": PICKS["tuned"], "untuned": PICKS["tuned"]}
    record = confirm.analyse(str(results), tuned_file(tmp_path / "tuned.json", picks), resamples=300)
    rows = record["metrics"]["cider"]["rows"]
    assert [r["roles"] for r in rows if r["roles"]] == [["tuned length control"], ["tuned", "no_push", "untuned"], ["no_prior"]]
    assert [a["against"] for a in record["metrics"]["cider"]["tuned_against"]] == [
        "the tuned length control", "the pick without a prior"]
    assert "<- tuned, best without a push, fixed before tuning" in confirm.table(record)


def test_when_the_best_length_control_is_plain_decoding_that_is_the_baseline(results, tmp_path):
    record = confirm.analyse(str(results), tuned_file(tmp_path / "tuned.json", eos_bias=0.0), resamples=300)
    rows = record["metrics"]["cider"]["rows"]
    assert rows[0]["roles"] == ["tuned length control"] and all(not r["roles"] for r in rows[1:3])
    tuned = next(r for r in rows if r["roles"] == ["tuned"])
    assert record["rule"]["gain"] == pytest.approx(tuned["change"])


def stub_scores(monkeypatch, per_setting, n=200):
    """Per-clip scores chosen by the test in place of CIDEr: {first word of the caption: array}."""
    def clip_scores(preds):
        key = next(iter(preds.values()))["prediction"].split()[0]
        return per_setting[key], np.full(n, 5.0 if key != "plain" else 4.0)
    monkeypatch.setattr(by_style, "clip_scores", clip_scores)


def flat_results(tmp_path, n=200):
    out = tmp_path / "c_run_s1" / "style_prior_clotho_first10"
    out.mkdir(parents=True)
    (out / "inputs.txt").write_text("SET_evaluation=/clotho/test.csv:test\n")
    make = lambda word: {f"c{i}": {"prediction": f"{word} {i}", "references": [f"r {i}"]} for i in range(n)}
    for (folder, stem), word in ((("base", ""), "plain"), (("length", "eos-1"), "control"),
                                 (("clotho/lm", "a0.3_b0.6"), "tuned")):
        put(out / folder, "evaluation", stem, make(word), metrics=False)
    return out


@pytest.mark.parametrize("gain, noise, go, stop", [
    (0.050, 0.0, True, False),          # over the bar, interval clear of zero
    (0.030, 0.0, True, False),          # the bar itself counts
    (0.020, 0.0, False, False),         # between the two bars
    (0.010, 0.0, False, True),          # under the stopping bar
    (-0.020, 0.0, False, True),
    (0.050, 2.0, False, True),          # large on average, but the interval includes zero
])
def test_the_rule_on_one_run(tmp_path, monkeypatch, gain, noise, go, stop):
    n = 200
    rng = np.random.default_rng(5)
    control = rng.normal(0.25, 0.1, n)
    wobble = rng.normal(0, noise, n)
    tuned = control + gain + wobble - wobble.mean()
    stub_scores(monkeypatch, {"plain": control - 0.03, "control": control, "tuned": tuned})
    picks = {"tuned": ("lm", 0.3, 0.6, 0.0)}
    record = confirm.analyse(str(flat_results(tmp_path)), tuned_file(tmp_path / "tuned.json", picks), resamples=400)
    assert record["rule"]["gain"] == pytest.approx(gain, abs=1e-9)
    assert (record["rule"]["go"], record["rule"]["stop"]) == (go, stop)
    text = confirm.table(record)
    expected = ("reaches the bar for going on" if go else "is at the bar for stopping" if stop
                else "is between the two bars")
    assert expected in text and f"is {gain:+.3f} [" in text
    assert "the rule asks for the same on every seed" in text


def test_the_bars_can_be_moved(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    control = rng.normal(0.25, 0.1, 200)
    stub_scores(monkeypatch, {"plain": control - 0.03, "control": control, "tuned": control + 0.02})
    tuned = tuned_file(tmp_path / "tuned.json", {"tuned": ("lm", 0.3, 0.6, 0.0)})
    out = str(flat_results(tmp_path))
    assert confirm.analyse(out, tuned, resamples=300, go=0.02, stop=0.01)["rule"]["go"]
    assert confirm.analyse(out, tuned, resamples=300, go=0.05, stop=0.025)["rule"]["stop"]
    with pytest.raises(SystemExit, match="--stop is 0 or more and at most --go"):
        confirm.main([out, "--tuned", tuned, "--go", "0.01", "--stop", "0.02"])


def score_fense(out, sbert_of, broken=()):
    """FENSE files as style_prior.fense leaves them: sbert_of(folder, stem) -> similarity of every clip."""
    for path in sorted(out.rglob("preds_evaluation*.json")):
        stem = path.stem[len("preds_evaluation"):].lstrip("_")
        folder = str(path.parent.relative_to(out))
        preds = json.loads(path.read_text())
        prob = np.full(len(preds), 0.97 if (folder, stem) in broken else 0.02)
        fense.write_score(path.parent, "evaluation", stem, preds, np.full(len(preds), sbert_of(folder, stem)), prob)


def test_fense_gets_the_same_two_tables_when_every_setting_is_scored(results, tmp_path):
    tuned = tuned_file(tmp_path / "tuned.json")
    sims = {("base", ""): 0.50, ("length", "eos-1"): 0.52, ("clotho/lm", "a0.3_b0.6_eos-1"): 0.58}
    score_fense(results, lambda folder, stem: sims.get((folder, stem), 0.40), broken={("clotho/lm", "a0.3_b0.3")})
    record = confirm.analyse(str(results), tuned, resamples=300)
    rows = {r["label"]: r for r in record["metrics"]["fense"]["rows"]}
    assert rows["plain decoding"]["score"] == pytest.approx(0.50)
    assert rows["clotho LM, prior lm, a=0.3 b=0.6 push=-1"]["change"] == pytest.approx(0.08)
    assert rows["clotho LM, prior lm, a=0.3 b=0.3"]["score"] == pytest.approx(0.04)           # a fluency error on every clip
    against = {a["against"]: a["difference"] for a in record["metrics"]["fense"]["tuned_against"]}
    assert against == {"the tuned length control": pytest.approx(0.06), "the pick without a prior": pytest.approx(0.18),
                       "the pick without a length push": pytest.approx(0.18),
                       "the setting fixed before tuning": pytest.approx(0.54)}
    assert record["rule"]["fense_change"] == pytest.approx(0.08) and record["rule"]["fense_falls"] is False
    text = confirm.table(record)
    assert "FENSE of the tuned fusion, minus" in text and "which is not a fall" in text
    assert "FENSE: not scored" not in text and "SPIDEr-FL: not scored for every setting here" in text
    # The CIDEr part is what it was without FENSE.
    (results / "clotho" / "lm" / "fense_evaluation_a0.3_b0.3.json").unlink()
    without = confirm.analyse(str(results), tuned, resamples=300)
    assert without["metrics"]["cider"] == record["metrics"]["cider"] and "fense" not in without["metrics"]
    assert "FENSE: not scored for every setting here" in confirm.table(without)


def test_a_fall_in_fense_is_an_interval_entirely_below_zero(results, tmp_path):
    tuned = tuned_file(tmp_path / "tuned.json")
    score_fense(results, lambda folder, stem: 0.5, broken={("clotho/lm", "a0.3_b0.6_eos-1")})
    record = confirm.analyse(str(results), tuned, resamples=300)
    assert record["rule"]["fense_change"] == pytest.approx(-0.45) and record["rule"]["fense_falls"] is True
    assert "which is a fall" in confirm.table(record)


def test_what_is_not_decoded_yet_is_named(results, tmp_path):
    tuned = tuned_file(tmp_path / "tuned.json", {**PICKS, "tuned": ("lm", 0.6, 1.2, -2.0)})
    with pytest.raises(SystemExit, match="clotho LM, prior lm, a=0.6 b=1.2 push=-2 is not decoded for 'evaluation'"):
        confirm.analyse(str(results), tuned, resamples=300)
    with pytest.raises(SystemExit, match="length control, eos -3 is not decoded for 'evaluation'"):
        confirm.analyse(str(results), tuned_file(tmp_path / "tuned.json", eos_bias=-3.0), resamples=300)


def test_the_set_the_picks_were_chosen_on_is_refused(results, tmp_path):
    tuned = tuned_file(tmp_path / "tuned.json", spec="/clotho/test.csv:test")
    with pytest.raises(SystemExit, match="is the set the picks were chosen on"):
        confirm.analyse(str(results), tuned, resamples=300)


def test_captions_scored_another_way_or_for_other_clips_stop_it(results, tmp_path):
    tuned = tuned_file(tmp_path / "tuned.json")
    path = results / "length" / "metrics_evaluation_eos-1.json"
    kept = path.read_text()
    path.write_text(json.dumps({"CIDEr": 0.123, "mean_words": 4.0}))
    with pytest.raises(SystemExit, match="says 0.123000; nothing is reported"):
        confirm.analyse(str(results), tuned, resamples=300)
    path.write_text(kept)
    preds = captions(SETTINGS["clotho/none", "a0_b0.6_eos-1"])
    preds.pop("clip00")
    put(results / "clotho" / "none", "evaluation", "a0_b0.6_eos-1", preds)
    with pytest.raises(SystemExit, match="does not hold the clips and references of plain decoding"):
        confirm.analyse(str(results), tuned, resamples=300)


def test_table_and_main(results, tmp_path, capsys):
    tuned = tuned_file(tmp_path / "tuned.json")
    confirm.main([str(results), "--tuned", tuned, "--resamples", "300"])
    out = capsys.readouterr().out
    assert out == (results / "confirm.txt").read_text()
    lines = out.splitlines()
    assert lines[:3] == ["c_run_s42", "evaluation: 40 clips",
                         f"settings picked on validation ({tuned}, made 2026-12-03 10:00:00)"]
    assert any(l.startswith("length control, eos -1") and l.endswith("<- tuned length control") for l in lines)
    assert any(l.startswith("clotho LM, prior lm, a=0.3 b=0.6 push=-1") and l.endswith("<- tuned") for l in lines)
    assert not any("b=0.9" in l or "allowed tokens" in l for l in lines)
    assert "CIDEr of the tuned fusion, minus" in lines
    gain = json.loads((results / "confirm.json").read_text())["rule"]["gain"]
    assert any(l.startswith("  the tuned length control") and l.split()[4] == f"{gain:+.3f}" for l in lines)
    for flags in (["--resamples", "10"], ["--set", "validation"]):
        with pytest.raises(SystemExit):
            confirm.main([str(results), "--tuned", tuned, *flags])
    with pytest.raises(SystemExit, match="no style_prior results"):
        confirm.main([str(tmp_path / "nowhere"), "--tuned", tuned])


def test_stage3_reads_fense_against_the_tuned_length_control(results, tmp_path, capsys):
    """Stage 3's rule: FENSE of the tuned fusion must not fall against the tuned length control
    (stage 2's: against plain decoding). Here it rises over plain decoding but falls against the control."""
    tuned = tuned_file(tmp_path / "tuned.json")
    sims = {("base", ""): 0.50, ("length", "eos-1"): 0.70, ("clotho/lm", "a0.3_b0.6_eos-1"): 0.58}
    score_fense(results, lambda folder, stem: sims.get((folder, stem), 0.40))
    plain = confirm.analyse(str(results), tuned, resamples=300)
    assert plain["fense_against"] == "plain" and plain["rule"]["fense_falls"] is False
    assert plain["rule"]["fense_change"] == pytest.approx(0.08)
    stage3 = confirm.analyse(str(results), tuned, resamples=300, go=0.02, stop=0.01, fense_against="length")
    assert stage3["rule"]["fense_change"] == pytest.approx(-0.12) and stage3["rule"]["fense_falls"] is True
    assert stage3["metrics"] == plain["metrics"] and (stage3["go"], stage3["stop"]) == (0.02, 0.01)
    text = confirm.table(stage3)
    assert "FENSE against the tuned length control: -0.120" in text and "which is a fall" in text
    assert "FENSE against plain decoding" in confirm.table(plain)
    confirm.main([str(results), "--tuned", tuned, "--resamples", "300", "--go", "0.02", "--stop", "0.01",
                  "--fense_against", "length", "--no_write"])
    assert "FENSE against the tuned length control" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        confirm.main([str(results), "--tuned", tuned, "--fense_against", "control"])


def test_picks_are_confirmed_only_on_their_own_retrieval_family(results, tmp_path):
    tuned = tuned_file(tmp_path / "tuned.json")
    with open(results / "inputs.txt", "a") as f:
        f.write("DATASTORE=ds-clotho\nRETRIEVER=laion/clap-htsat-unfused\n")
    with pytest.raises(SystemExit, match="made on runs decoded with no retrieval"):
        confirm.analyse(str(results), tuned, resamples=300)
    record = json.loads(open(tuned).read())
    record["retrieval"] = {"retriever": "drcap-clap sha256=x", "datastore": "ds-clotho"}
    open(tuned, "w").write(json.dumps(record))
    with pytest.raises(SystemExit, match="but .* was decoded with"):
        confirm.analyse(str(results), tuned, resamples=300)
    record["retrieval"] = {"retriever": "laion/clap-htsat-unfused", "datastore": "ds-clotho"}
    open(tuned, "w").write(json.dumps(record))
    assert confirm.analyse(str(results), tuned, resamples=300)["rule"]

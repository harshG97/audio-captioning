"""Stage 3's report: arms found by convention, the rule read from confirm.json and
checked, the family verdicts and their reading together, the bands, the copy
rates, and what makes it stop."""
import json

import numpy as np
import pytest

from style_prior import by_style, retrieve, stage3_report as report
from style_prior.tests.test_by_style import captions

N = 40
LAION = retrieve.LAION_MODEL
DRCAP = "drcap-clap sha256=abc"
RETRIEVERS = {"laion": LAION, "drcap": DRCAP}
DEFAULT = {"A": 0.19, "B": 0.28, "C": 0.20, "D": 0.23, "Dt": 0.29, "E": 0.33, "F": 0.25}


def value_of(prediction):
    return float(prediction.split()[0][1:])


@pytest.fixture(autouse=True)
def stand_in_scores(monkeypatch):
    """Per-clip CIDEr is the number a caption starts with (x0.123456 ...); one word per caption."""
    def clip_scores(preds):
        return (np.array([value_of(v["prediction"]) for v in preds.values()]),
                np.ones(len(preds)))
    monkeypatch.setattr(by_style, "clip_scores", clip_scores)
    monkeypatch.setattr(retrieve, "datastore", lambda csv, dataset: (np.array(["d1", "d2"]), ["X0.500000, ds!", "other"]))


REFS = {clip: v["references"] for clip, v in captions(lambda i, style: "").items()}


def preds_of(values, tag, order=None):
    clips = order or list(REFS)
    return {c: {"prediction": f"x{v:.6f} {tag}", "references": REFS[c]} for c, v in zip(clips, values)}


def put(where, name, stem, preds):
    where.mkdir(parents=True, exist_ok=True)
    suffix = f"_{stem}" if stem else ""
    (where / f"preds_{name}{suffix}.json").write_text(json.dumps(preds))
    mean = float(np.mean([value_of(v["prediction"]) for v in preds.values()]))
    (where / f"metrics_{name}{suffix}.json").write_text(json.dumps({"CIDEr": mean, "mean_words": 1.0}))


def inputs(folder, retriever=None, datastore=None, spec="/clotho/test.csv:test"):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["FEAT_DIR=/f", "DATASET=clotho", f"SET_evaluation={spec}"]
    if retriever:
        lines += ["DATASET_CACHE_DIR=/c", f"DATASTORE={datastore}", f"RETRIEVER={retriever}"]
    (folder / "inputs.txt").write_text("\n".join(lines) + "\n")


def picks_file(path, retrieval=None, pick=("lm", 0.6, 0.9, -3.0), eos=-3.0):
    record = {"made": "2026-12-05", "set": "validation", "set_spec": "/clotho/val.csv:val", "folders": [],
              "target": "clotho", "length": {"eos_bias": eos},
              "picks": {"tuned": dict(zip(("prior", "a", "b", "push"), pick))}}
    if retrieval:
        record["retrieval"] = retrieval
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return path


def arm_values(level, rng, noise=0.01):
    return np.round(level + rng.normal(0, noise, N), 6)


def build(tmp_path, gains=None, levels=None, families=("laion", "drcap"), seeds=("42", "1"), confirm=True,
          fense_falls=False, copy_e=False, own_ref=0):
    """A scratch folder with every arm decoded. gains[(family, seed)] sets E - D'."""
    root = tmp_path / "scratch"
    style = root / "style_prior"
    picks_file(style / "clotho_tuned_first10.json", pick=("lm", 0.6, 0.6, -2.0))
    rng = np.random.default_rng(7)
    made = {}
    for family in families:
        retrieval = {"retriever": RETRIEVERS[family], "datastore": "ds-clotho"}
        picks = picks_file(style / f"clotho_tuned_first10_kr-{family}.json", retrieval)
        cache_dir = root / f"clotho_retrieval_{family}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        f_values = arm_values(DEFAULT["F"], rng)
        cache = {c: [f"x{v:.6f} top", "x0.100000 second", "x0.100000 third", "x0.100000 fourth"]
                 for c, v in zip(REFS, f_values)}
        for c in list(REFS)[:own_ref]:
            cache[c][3] = REFS[c][0]
        made[(family, "cache")] = cache
        for s in seeds:
            lv = {**DEFAULT, **(levels or {})}
            base = root / "runs" / f"{report.FAMILIES[family]}_s{s}" / "style_prior_clotho_first10"
            clotho, ac = base.parent / (base.name + "_ds-clotho"), base.parent / (base.name + "_ds-ac")
            inputs(clotho, RETRIEVERS[family], "ds-clotho")
            inputs(ac, RETRIEVERS[family], "ds-ac")
            d, dt = arm_values(lv["D"], rng), arm_values(lv["Dt"], rng)
            gain = (gains or {}).get((family, s), lv["E"] - lv["Dt"])
            e = np.round(dt + gain + rng.normal(0, 0.003, N), 6)
            put(clotho / "base", "evaluation", "", preds_of(d, "d"))
            put(clotho / "length", "evaluation", "eos-3", preds_of(dt, "dt"))
            e_preds = preds_of(e, "e")
            if copy_e:      # E copies the second caption in its prompt on the first half of the clips
                for c in list(REFS)[:N // 2]:
                    e_preds[c]["prediction"] = cache[c][1]
            put(clotho / "clotho" / "lm", "evaluation", "a0.6_b0.9_eos-3", e_preds)
            put(ac / "base", "evaluation", "", preds_of(arm_values(lv["C"], rng), "c"))
            e_mean = np.mean([value_of(v["prediction"]) for v in e_preds.values()])
            made[(family, s)] = float(e_mean - dt.mean())
            if confirm:
                rule = {"gain": made[(family, s)], "interval": [made[(family, s)] - 0.004, made[(family, s)] + 0.004],
                        "fense_change": -0.02 if fense_falls else 0.01,
                        "fense_interval": [-0.03, -0.01] if fense_falls else [0.0, 0.02], "fense_falls": fense_falls}
                (clotho / "confirm.json").write_text(json.dumps(
                    {"folder": str(clotho), "tuned": str(picks), "go": 0.02, "stop": 0.01,
                     "fense_against": "length", "rule": rule}))
        (cache_dir / "retrieved_top4_ds-clotho_test.json").write_text(json.dumps(cache))
    for s in seeds:
        k0 = root / "runs" / f"{report.K0_RUN}_s{s}" / "style_prior_clotho_first10_a100"
        inputs(k0)
        lv = {**DEFAULT, **(levels or {})}
        put(k0 / "base", "evaluation", "", preds_of(arm_values(lv["A"], rng), "a"))
        put(k0 / "clotho" / "lm", "evaluation", "a0.6_b0.6_eos-2", preds_of(arm_values(lv["B"], rng), "b"))
    return root, made


def run(root, **kw):
    return report.analyse(str(root), kw.pop("k0_tag", "a100"), kw.pop("seeds", ["42", "1"]), resamples=500, **kw)


def comparison(record, seed, name, family):
    return next(c for c in record["per_seed"][seed]["comparisons"] if c["name"] == name and c["family"] == family)


def test_every_arm_is_found_and_the_rule_is_read(tmp_path):
    root, made = build(tmp_path)
    record = run(root)
    arms = record["per_seed"]["42"]["arms"]
    assert set(arms) == {"A", "B"} | {f"{x}:{f}" for f in ("laion", "drcap") for x in ("C", "D", "Dt", "E", "F")}
    assert arms["E:laion"]["scores"]["cider"] == pytest.approx(DEFAULT["E"], abs=0.01)
    rule = record["per_seed"]["42"]["rules"]["drcap"]
    assert rule["gain"] == pytest.approx(made[("drcap", "42")])
    assert comparison(record, "42", "E - D'", "drcap")["metrics"]["cider"]["difference"] == pytest.approx(rule["gain"])
    assert record["families"]["laion"]["verdict"] == record["families"]["drcap"]["verdict"] == "stacks"
    assert record["together"] == "the fusion is complementary to retrieval, whichever retriever"
    assert record["missing"] == []


@pytest.mark.parametrize("laion, drcap, laion_verdict, drcap_verdict, reading", [
    ((0.04, 0.04), (0.04, 0.04), "stacks", "stacks", "complementary"),
    ((0.005, 0.004), (0.003, 0.0), "redundant", "redundant", "redundant once retrieval is in"),
    ((0.04, 0.04), (0.004, 0.002), "stacks", "redundant", "with KR-laion only"),
    ((0.003, 0.002), (0.05, 0.03), "redundant", "stacks", "with KR-drcap only"),
    ((0.04, 0.015), (0.04, 0.04), "more seeds", "stacks", "KR-laion needs the three more seeds"),
])
def test_family_verdicts_and_their_reading_together(tmp_path, laion, drcap, laion_verdict, drcap_verdict, reading):
    gains = {("laion", "42"): laion[0], ("laion", "1"): laion[1], ("drcap", "42"): drcap[0], ("drcap", "1"): drcap[1]}
    root, _ = build(tmp_path, gains=gains)
    record = run(root)
    assert record["families"]["laion"]["verdict"] == laion_verdict
    assert record["families"]["drcap"]["verdict"] == drcap_verdict
    assert reading in record["together"]


def test_the_verdict_rules_one_by_one():
    rule = lambda gain, low, high, falls=False: {"gain": gain, "interval": [low, high], "fense_falls": falls}
    assert report.family_verdict([rule(0.02, 0.001, 0.04), rule(0.03, 0.01, 0.05)]) == "stacks"     # the bar itself
    assert report.family_verdict([rule(0.03, 0.01, 0.05, falls=True), rule(0.03, 0.01, 0.05)]) == "more seeds"
    assert report.family_verdict([rule(0.03, -0.001, 0.05), rule(0.03, 0.01, 0.05)]) == "more seeds"
    assert report.family_verdict([rule(0.015, -0.01, 0.04), rule(0.03, -0.001, 0.06)]) == "redundant"  # both include 0
    assert report.family_verdict([rule(0.009, 0.001, 0.02), rule(0.0, 0.001, 0.003)]) == "redundant"   # both under
    assert report.family_verdict([rule(0.009, 0.001, 0.02), rule(0.03, 0.01, 0.05)]) == "more seeds"
    assert report.family_verdict([{"gain": 0.03, "interval": [0.01, 0.05]}] * 2) is None   # FENSE not scored
    assert report.family_verdict([rule(0.03, 0.01, 0.05), None]) is None


def test_a_fall_in_fense_keeps_it_from_stacking(tmp_path):
    root, _ = build(tmp_path, fense_falls=True)
    assert run(root)["families"]["drcap"]["verdict"] == "more seeds"


def test_the_second_question_and_its_bands():
    r = lambda low, high: {"interval": [low, high]}
    assert report.band([r(-0.019, 0.01), r(-0.01, 0.02)]) == "the fusion alone is within 0.02 of retrieval"
    assert report.band([r(-0.06, -0.021), r(-0.05, -0.03)]) == "retrieval is clearly better"
    assert report.band([r(-0.03, -0.01), r(-0.01, 0.02)]) == "reported as it is"
    assert report.band([r(-0.01, 0.01), None]) is None


def test_b_minus_d_pairs_k0_and_kr_of_the_same_seed(tmp_path):
    root, _ = build(tmp_path, levels={"B": 0.28, "Dt": 0.29, "E": 0.33})
    record = run(root)
    got = comparison(record, "1", "B - D'", "laion")["metrics"]["cider"]
    arms = record["per_seed"]["1"]["arms"]
    assert got["difference"] == pytest.approx(arms["B"]["scores"]["cider"] - arms["Dt:laion"]["scores"]["cider"])
    assert record["families"]["laion"]["second_question"] == "the fusion alone is within 0.02 of retrieval"


def test_the_other_comparisons_are_there(tmp_path):
    root, _ = build(tmp_path)
    names = {(c["name"], c["family"]) for c in run(root)["per_seed"]["42"]["comparisons"]}
    for family in ("laion", "drcap"):
        for name in ("E - D'", "B - D'", "D - C", "C - A", "E - F", "D' - F", "D - F"):
            assert (name, family) in names
    for x in ("C", "D", "D'", "E", "F"):
        assert (f"{x} drcap - laion", "both") in names


def test_copy_rates_and_own_references(tmp_path):
    root, _ = build(tmp_path, copy_e=True, own_ref=4)
    result = run(root)["per_seed"]["42"]
    assert result["copy"]["laion"]["E"]["in_prompt"] == pytest.approx(0.5)
    assert result["copy"]["laion"]["D"]["in_prompt"] == 0.0
    assert result["own_reference"]["laion"] == pytest.approx(4 / N)


def test_the_third_and_fourth_captions_are_not_in_a_k3_prompt(tmp_path):
    root, made = build(tmp_path)
    cache = made[("laion", "cache")]
    clotho = root / "runs" / f"{report.FAMILIES['laion']}_s42" / "style_prior_clotho_first10_ds-clotho" / "clotho" / "lm"
    preds = json.loads((clotho / "preds_evaluation_a0.6_b0.9_eos-3.json").read_text())
    for c in preds:
        preds[c]["prediction"] = cache[c][3]          # the fourth: retrieved, but not in the prompt
    arm = {"preds": preds}
    assert report.copy_rates(arm, cache, 3, set())["in_prompt"] == 0.0
    assert report.copy_rates(arm, cache, 4, set())["in_prompt"] == 1.0


def test_copies_of_any_datastore_caption_are_counted_after_normalising():
    arm = {"preds": {"c1": {"prediction": "x0.5   DS"}, "c2": {"prediction": "something else"}}}
    cache = {"c1": [], "c2": []}
    assert report.copy_rates(arm, cache, 3, {report.norm("X0.500000, ds!"), report.norm("x0.5 ds")})["in_datastore"] == 0.5


def test_f_is_the_top_caption_scored(tmp_path):
    root, made = build(tmp_path)
    record = run(root)
    expected = np.mean([value_of(v[0]) for v in made[("drcap", "cache")].values()])
    assert record["per_seed"]["42"]["arms"]["F:drcap"]["scores"]["cider"] == pytest.approx(expected)


def test_one_family_alone_is_reported_and_the_other_is_named_missing(tmp_path):
    root, _ = build(tmp_path, families=("laion",))
    record = run(root)
    assert record["families"]["laion"]["verdict"] == "stacks"
    assert record["families"]["drcap"]["verdict"] is None
    assert any("KR-drcap: no picks" in m for m in record["missing"])
    assert "not read yet" in record["together"]


def test_without_confirm_there_is_no_verdict(tmp_path):
    root, _ = build(tmp_path, confirm=False)
    record = run(root)
    assert record["families"]["laion"]["verdict"] is None
    assert any("no confirm.json" in m for m in record["missing"])


def edit_confirm(root, family, seed, **changes):
    path = (root / "runs" / f"{report.FAMILIES[family]}_s{seed}" / "style_prior_clotho_first10_ds-clotho"
            / "confirm.json")
    record = json.loads(path.read_text())
    for key, value in changes.items():
        if key == "gain":
            record["rule"]["gain"] = value
        else:
            record[key] = value
    path.write_text(json.dumps(record))


@pytest.mark.parametrize("change, message", [
    ({"go": 0.03}, "stage 3's rule"),
    ({"fense_against": "plain"}, "stage 3's rule"),
    ({"tuned": "/elsewhere/clotho_tuned_first10_kr-laion.json"}, "was made with the picks in"),
    ({"gain": 0.5}, "decoded again after confirming"),
])
def test_a_confirm_record_that_does_not_fit_stops_it(tmp_path, change, message):
    root, _ = build(tmp_path)
    edit_confirm(root, "laion", "1", **change)
    with pytest.raises(SystemExit, match=message):
        run(root)


def test_picks_of_the_other_family_stop_it(tmp_path):
    root, _ = build(tmp_path)
    picks = root / "style_prior" / "clotho_tuned_first10_kr-drcap.json"
    record = json.loads(picks.read_text())
    record["retrieval"] = {"retriever": LAION, "datastore": "ds-clotho"}
    picks.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="picks were made on"):
        run(root)


def test_a_folder_of_the_wrong_family_stops_it(tmp_path):
    root, _ = build(tmp_path)
    folder = root / "runs" / f"{report.FAMILIES['drcap']}_s42" / "style_prior_clotho_first10_ds-ac"
    inputs(folder, LAION, "ds-ac")
    with pytest.raises(SystemExit, match="not KR-drcap with ds-ac"):
        run(root)


def test_k0_folders_must_be_without_retrieval(tmp_path):
    root, _ = build(tmp_path)
    inputs(root / "runs" / f"{report.K0_RUN}_s42" / "style_prior_clotho_first10_a100", LAION, "ds-clotho")
    with pytest.raises(SystemExit, match="decoded with retrieval"):
        run(root)


def test_validation_folders_are_refused(tmp_path):
    root, _ = build(tmp_path)
    inputs(root / "runs" / f"{report.FAMILIES['laion']}_s42" / "style_prior_clotho_first10_ds-clotho",
           LAION, "ds-clotho", spec="/clotho/val.csv:val")
    with pytest.raises(SystemExit, match="is not Clotho evaluation"):
        run(root)


def test_other_clips_or_references_stop_it(tmp_path):
    root, _ = build(tmp_path)
    where = root / "runs" / f"{report.K0_RUN}_s1" / "style_prior_clotho_first10_a100" / "base"
    preds = json.loads((where / "preds_evaluation.json").read_text())
    first = next(iter(preds))
    preds[first]["references"] = ["another reference"]
    put(where, "evaluation", "", preds)
    with pytest.raises(SystemExit, match="cannot be compared clip by clip"):
        run(root)


def test_a_cache_missing_a_clip_stops_it(tmp_path):
    root, _ = build(tmp_path)
    path = root / "clotho_retrieval_laion" / "retrieved_top4_ds-clotho_test.json"
    cache = json.loads(path.read_text())
    cache.pop(next(iter(cache)))
    path.write_text(json.dumps(cache))
    with pytest.raises(SystemExit, match="no retrieved caption"):
        run(root)


def test_clip_order_does_not_matter(tmp_path):
    root, _ = build(tmp_path)
    first = run(root)
    before = first["per_seed"]["42"]["arms"]["E:laion"]["scores"]["cider"]
    interval_before = comparison(first, "42", "E - D'", "laion")["metrics"]["cider"]["interval"]
    where = root / "runs" / f"{report.FAMILIES['laion']}_s42" / "style_prior_clotho_first10_ds-clotho" / "clotho" / "lm"
    preds = json.loads((where / "preds_evaluation_a0.6_b0.9_eos-3.json").read_text())
    put(where, "evaluation", "a0.6_b0.9_eos-3", dict(reversed(list(preds.items()))))
    record = run(root)
    assert record["per_seed"]["42"]["arms"]["E:laion"]["scores"]["cider"] == pytest.approx(before)
    assert comparison(record, "42", "E - D'", "laion")["metrics"]["cider"]["difference"] == pytest.approx(
        record["per_seed"]["42"]["rules"]["laion"]["gain"])
    # clip by clip: the same clips are paired whatever order a file lists them in
    assert comparison(record, "42", "E - D'", "laion")["metrics"]["cider"]["interval"] == pytest.approx(interval_before)


def test_main_writes_the_report_without_any_caption(tmp_path, capsys):
    root, _ = build(tmp_path)
    out = tmp_path / "report"
    report.main(["--k0_tag", "a100", "--scratch", str(root), "--resamples", "200", "--out", str(out)])
    text = (out / "report.txt").read_text()
    assert text == capsys.readouterr().out
    assert "KR-drcap: rule stacks" in text and "read together" in text and "RECAP" in text
    assert "E - D' [laion]" in text and "copy rates" in text
    record = json.loads((out / "report.json").read_text())
    assert record["families"]["drcap"]["verdict"] == "stacks"
    everything = text + (out / "report.json").read_text()
    assert not any(ref in everything for refs in REFS.values() for ref in refs)
    assert "x0.100000 second" not in everything and " top\"" not in everything


def test_the_k0_tag_must_be_given():
    with pytest.raises(SystemExit):
        report.main([])

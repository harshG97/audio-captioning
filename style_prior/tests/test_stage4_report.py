"""Stage 4's report: arms found by convention on AudioCaps test, the two rules read from
confirm.json and checked, the verdicts, the bands, the copy rates, and what makes it stop."""
import json

import numpy as np
import pytest

from style_prior import by_style, retrieve, stage4_report as report
from style_prior.tests.test_by_style import captions

N = 40
DRCAP = "drcap-clap sha256=abc"
DEFAULT = {"A": 0.20, "At": 0.24, "B": 0.29, "C": 0.21, "D": 0.24, "Dt": 0.29, "E": 0.34, "F": 0.25}


def value_of(prediction):
    return float(prediction.split()[0][1:])


@pytest.fixture(autouse=True)
def stand_in_scores(monkeypatch):
    """Per-clip CIDEr is the number a caption starts with (x0.123456 ...); one word per caption."""
    monkeypatch.setattr(by_style, "clip_scores", lambda preds: (
        np.array([value_of(v["prediction"]) for v in preds.values()]), np.ones(len(preds))))
    monkeypatch.setattr(retrieve, "datastore", lambda csv, dataset: (np.array(["d1"]), ["X0.500000, ds!"]))


REFS = {clip: v["references"] for clip, v in captions(lambda i, style: "").items()}


def preds_of(values, tag):
    return {c: {"prediction": f"x{v:.6f} {tag}", "references": REFS[c]} for c, v in zip(REFS, values)}


def put(where, stem, preds):
    where.mkdir(parents=True, exist_ok=True)
    suffix = f"_{stem}" if stem else ""
    (where / f"preds_evaluation{suffix}.json").write_text(json.dumps(preds))
    mean = float(np.mean([value_of(v["prediction"]) for v in preds.values()]))
    (where / f"metrics_evaluation{suffix}.json").write_text(json.dumps({"CIDEr": mean, "mean_words": 1.0}))


def inputs(folder, datastore=None, dataset="audiocaps", spec="data/test.csv:test"):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["FEAT_DIR=/f", f"DATASET={dataset}", f"SET_evaluation={spec}"]
    if datastore:
        lines += ["DATASET_CACHE_DIR=/c", f"DATASTORE={datastore}", f"RETRIEVER={DRCAP}"]
    (folder / "inputs.txt").write_text("\n".join(lines) + "\n")


def picks_file(path, retrieval=None, pick=("lm", 0.6, 0.9, 1.0), eos=1.0):
    record = {"set": "validation", "set_spec": "data/val.csv:val", "folders": [], "target": "all",
              "length": {"eos_bias": eos}, "picks": {"tuned": dict(zip(("prior", "a", "b", "push"), pick))},
              "dataset": "audiocaps"}
    if retrieval:
        record["retrieval"] = retrieval
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return path


def confirm_json(folder, picks, gain, go, stop, against, fense_falls=False):
    rule = {"gain": gain, "interval": [gain - 0.004, gain + 0.004], "fense_change": -0.02 if fense_falls else 0.01,
            "fense_interval": [-0.03, -0.01] if fense_falls else [0.0, 0.02], "fense_falls": fense_falls}
    (folder / "confirm.json").write_text(json.dumps({"folder": str(folder), "tuned": str(picks), "go": go,
                                                     "stop": stop, "fense_against": against, "rule": rule}))


def build(tmp_path, levels=None, kr_gain=None, k0_gain=None, seeds=("42", "1"), confirm=True, own_ref=0,
          k0_bars=(0.03, 0.015, "plain"), kr_bars=(0.02, 0.01, "length")):
    root = tmp_path / "scratch"
    style = root / "style_prior"
    rng = np.random.default_rng(3)
    lv = {**DEFAULT, **(levels or {})}
    k0_picks = picks_file(style / "audiocaps_tuned_first10.json", pick=("lm", 0.6, 0.6, 2.0), eos=2.0)
    retrieval = {"retriever": DRCAP, "datastore": "ds-ac"}
    kr_picks = picks_file(style / "audiocaps_tuned_first10_kr-drcap.json", retrieval)
    cache_dir = root / "audiocaps_retrieval_drcap"
    cache_dir.mkdir(parents=True)
    f_values = np.round(lv["F"] + rng.normal(0, 0.01, N), 6)
    cache = {c: [f"x{v:.6f} topcap", "x0.1 secondcap", "x0.1 thirdcap", "x0.1 fourthcap"] for c, v in zip(REFS, f_values)}
    for c in list(REFS)[:own_ref]:
        cache[c][3] = REFS[c][0]
    (cache_dir / "retrieved_top4_ds-ac_test.json").write_text(json.dumps(cache))
    made = {}
    for s in seeds:
        k0 = root / "runs" / f"{report.K0_RUN}_s{s}" / "style_prior_audiocaps"
        inputs(k0)
        at = np.round(lv["At"] + rng.normal(0, 0.01, N), 6)
        b = np.round(at + (k0_gain or {}).get(s, lv["B"] - lv["At"]) + rng.normal(0, 0.003, N), 6)
        put(k0 / "base", "", preds_of(np.round(lv["A"] + rng.normal(0, 0.01, N), 6), "a"))
        put(k0 / "length", "eos2", preds_of(at, "at"))
        put(k0 / "all" / "lm", "a0.6_b0.6_eos2", preds_of(b, "b"))
        made[("K0", s)] = float(b.mean() - at.mean())
        base = root / "runs" / f"{report.FAMILIES['drcap']}_s{s}" / "style_prior_audiocaps"
        target, source = base.parent / (base.name + "_ds-ac"), base.parent / (base.name + "_ds-clotho")
        inputs(target, "ds-ac")
        inputs(source, "ds-clotho")
        dt = np.round(lv["Dt"] + rng.normal(0, 0.01, N), 6)
        e = np.round(dt + (kr_gain or {}).get(s, lv["E"] - lv["Dt"]) + rng.normal(0, 0.003, N), 6)
        put(target / "base", "", preds_of(np.round(lv["D"] + rng.normal(0, 0.01, N), 6), "d"))
        put(target / "length", "eos1", preds_of(dt, "dt"))
        put(target / "all" / "lm", "a0.6_b0.9_eos1", preds_of(e, "e"))
        put(source / "base", "", preds_of(np.round(lv["C"] + rng.normal(0, 0.01, N), 6), "c"))
        made[("drcap", s)] = float(e.mean() - dt.mean())
        if confirm:
            confirm_json(k0, k0_picks, made[("K0", s)], *k0_bars)
            confirm_json(target, kr_picks, made[("drcap", s)], *kr_bars)
    return root, made


def run(root, **kw):
    return report.analyse(str(root), kw.pop("seeds", ["42", "1"]), resamples=500, **kw)


def comparison(record, seed, name, family):
    return next(c for c in record["per_seed"][seed]["comparisons"] if c["name"] == name and c["family"] == family)


def test_every_arm_is_found_and_both_rules_are_read(tmp_path):
    root, made = build(tmp_path)
    record = run(root)
    arms = record["per_seed"]["42"]["arms"]
    assert set(arms) == {"A", "At", "B"} | {f"{x}:drcap" for x in ("C", "D", "Dt", "E", "F")}
    assert arms["E:drcap"]["scores"]["cider"] == pytest.approx(DEFAULT["E"], abs=0.01)
    assert record["k0"]["verdict"] == "transfers" and record["families"]["drcap"]["verdict"] == "stacks"
    rules = record["per_seed"]["1"]["rules"]
    assert rules["K0"]["gain"] == pytest.approx(made[("K0", "1")]) and rules["KR-drcap"]["gain"] == pytest.approx(made[("drcap", "1")])
    assert comparison(record, "42", "B - A'", "K0")["metrics"]["cider"]["difference"] == pytest.approx(made[("K0", "42")])
    assert comparison(record, "42", "E - D'", "drcap")["metrics"]["cider"]["difference"] == pytest.approx(made[("drcap", "42")])
    assert len([c for c in record["per_seed"]["42"]["comparisons"] if c["name"] == "B - A'"]) == 1
    assert record["missing"] == []


@pytest.mark.parametrize("k0_gain, kr_gain, k0_verdict, kr_verdict", [
    ({"42": 0.05, "1": 0.04}, {"42": 0.03, "1": 0.025}, "transfers", "stacks"),
    ({"42": 0.01, "1": 0.005}, {"42": 0.005, "1": 0.002}, "does not transfer", "redundant"),
    ({"42": 0.05, "1": 0.02}, {"42": 0.03, "1": 0.015}, "more seeds", "more seeds"),
])
def test_the_verdicts_use_each_rules_bars(tmp_path, k0_gain, kr_gain, k0_verdict, kr_verdict):
    root, _ = build(tmp_path, k0_gain=k0_gain, kr_gain=kr_gain)
    record = run(root)
    assert record["k0"]["verdict"] == k0_verdict and record["families"]["drcap"]["verdict"] == kr_verdict


def test_a_gain_between_the_two_rules_bars(tmp_path):
    """+0.025 passes stage 3's bar (KR) but not stage 2's (K0)."""
    root, _ = build(tmp_path, k0_gain={"42": 0.025, "1": 0.025}, kr_gain={"42": 0.025, "1": 0.025})
    record = run(root)
    assert record["k0"]["verdict"] == "more seeds" and record["families"]["drcap"]["verdict"] == "stacks"


def test_confirm_made_with_other_bars_is_refused(tmp_path):
    root, _ = build(tmp_path, k0_bars=(0.02, 0.01, "length"))
    with pytest.raises(SystemExit, match="the plan's rule here is go=0.03, stop=0.015, FENSE against plain"):
        run(root)
    root, _ = build(tmp_path / "b", kr_bars=(0.03, 0.015, "plain"))
    with pytest.raises(SystemExit, match="the plan's rule here is go=0.02, stop=0.01, FENSE against length"):
        run(root)


def test_a_gain_the_captions_no_longer_give_is_refused(tmp_path):
    root, _ = build(tmp_path)
    folder = root / "runs" / f"{report.FAMILIES['drcap']}_s42" / "style_prior_audiocaps_ds-ac"
    record = json.loads((folder / "confirm.json").read_text())
    record["rule"]["gain"] += 0.01
    (folder / "confirm.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="decoded again after confirming"):
        run(root)


def test_folders_of_another_dataset_or_datastore_are_refused(tmp_path):
    root, _ = build(tmp_path)
    k0 = root / "runs" / f"{report.K0_RUN}_s42" / "style_prior_audiocaps"
    inputs(k0, dataset="clotho")
    with pytest.raises(SystemExit, match="decoded on clotho, not AudioCaps"):
        run(root)
    root, _ = build(tmp_path / "b")
    source = root / "runs" / f"{report.FAMILIES['drcap']}_s1" / "style_prior_audiocaps_ds-clotho"
    inputs(source, "ds-ac")
    with pytest.raises(SystemExit, match="not KR-drcap with ds-clotho"):
        run(root)
    root, _ = build(tmp_path / "c")
    k0 = root / "runs" / f"{report.K0_RUN}_s1" / "style_prior_audiocaps"
    inputs(k0, spec="data/val.csv:val")
    with pytest.raises(SystemExit, match="is not AudioCaps test"):
        run(root)


def test_the_bands_copy_rates_and_own_reference(tmp_path):
    root, _ = build(tmp_path, levels={"B": 0.30, "Dt": 0.29}, own_ref=4)
    record = run(root)
    assert record["families"]["drcap"]["second_question"] == "the fusion alone is within 0.02 of retrieval"
    assert record["per_seed"]["42"]["own_reference"]["drcap"] == pytest.approx(4 / N)
    assert set(record["per_seed"]["42"]["copy"]["drcap"]) == {"D", "Dt", "E"}
    root, _ = build(tmp_path / "b", levels={"B": 0.20, "Dt": 0.30})
    assert run(root)["families"]["drcap"]["second_question"] == "retrieval is clearly better"


def test_what_is_missing_is_said_and_nothing_is_decided(tmp_path):
    root, _ = build(tmp_path, confirm=False)
    record = run(root)
    assert record["k0"]["verdict"] is None and record["families"]["drcap"]["verdict"] is None
    assert "seed 42: no confirm.json for K0 (submit.sh ac-confirm)" in record["missing"]
    assert "seed 1: no confirm.json for KR-drcap (submit.sh ac-confirm)" in record["missing"]
    (root / "style_prior" / "audiocaps_tuned_first10_kr-drcap.json").unlink()
    record = run(root)
    assert any(m.startswith("KR-drcap: no picks") for m in record["missing"])
    assert "E:drcap" not in record["per_seed"]["42"]["arms"]


def test_main_writes_the_report_without_captions(tmp_path, capsys):
    root, _ = build(tmp_path)
    report.main(["--scratch", str(root), "--resamples", "200"])
    out = root / "style_prior" / "stage4_report_first10"
    text = (out / "report.txt").read_text()
    assert "K0-clotho (stage 2's rule, B - A'): transfers" in text
    assert "KR-drcap (stage 3's rule, E - D'): stacks" in text and "DRCap, its own CLAP" in text
    both = text + (out / "report.json").read_text()
    assert "topcap" not in both and "x0." not in both and "secondcap" not in both
    assert capsys.readouterr().out == text


def test_confirm_with_fense_read_against_the_wrong_arm_is_refused(tmp_path):
    root, _ = build(tmp_path, kr_bars=(0.02, 0.01, "plain"))
    with pytest.raises(SystemExit, match="FENSE against plain; the plan's rule here is go=0.02"):
        run(root)


def test_a_fense_fall_on_one_seed_stops_a_yes(tmp_path):
    root, _ = build(tmp_path)
    folder = root / "runs" / f"{report.FAMILIES['drcap']}_s1" / "style_prior_audiocaps_ds-ac"
    record = json.loads((folder / "confirm.json").read_text())
    record["rule"].update(fense_change=-0.02, fense_interval=[-0.03, -0.01], fense_falls=True)
    (folder / "confirm.json").write_text(json.dumps(record))
    assert run(root)["families"]["drcap"]["verdict"] == "more seeds"


def test_one_interval_through_zero_is_not_a_stop(tmp_path):
    """A big gain on one seed and an interval through zero on the other: more seeds, not redundant."""
    root, _ = build(tmp_path, kr_gain={"42": 0.03, "1": 0.015})
    folder = root / "runs" / f"{report.FAMILIES['drcap']}_s1" / "style_prior_audiocaps_ds-ac"
    record = json.loads((folder / "confirm.json").read_text())
    record["rule"]["interval"] = [-0.001, record["rule"]["gain"] + 0.01]
    (folder / "confirm.json").write_text(json.dumps(record))
    assert run(root)["families"]["drcap"]["verdict"] == "more seeds"
    record["rule"]["gain"], record["rule"]["interval"] = 0.002, [-0.003, 0.007]
    (folder / "confirm.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="decoded again after confirming"):
        run(root)


def test_each_comparison_pairs_the_right_arms(tmp_path):
    root, _ = build(tmp_path, levels={"A": 0.10, "At": 0.15, "B": 0.22, "C": 0.30, "D": 0.40, "Dt": 0.50,
                                      "E": 0.57, "F": 0.65})
    record = run(root)
    means = {k: v["scores"]["cider"] for k, v in record["per_seed"]["42"]["arms"].items()}
    expected = {("B - A'", "K0"): ("B", "At"), ("E - D'", "drcap"): ("E:drcap", "Dt:drcap"),
                ("B - D'", "drcap"): ("B", "Dt:drcap"), ("D - C", "drcap"): ("D:drcap", "C:drcap"),
                ("C - A", "drcap"): ("C:drcap", "A"), ("E - F", "drcap"): ("E:drcap", "F:drcap"),
                ("D' - F", "drcap"): ("Dt:drcap", "F:drcap"), ("D - F", "drcap"): ("D:drcap", "F:drcap")}
    got = {(c["name"], c["family"]) for c in record["per_seed"]["42"]["comparisons"]}
    assert got == set(expected)
    for (name, family), (a, b) in expected.items():
        assert comparison(record, "42", name, family)["metrics"]["cider"]["difference"] == pytest.approx(means[a] - means[b])


def test_picks_or_folders_that_do_not_belong_together_are_refused(tmp_path):
    root, _ = build(tmp_path)
    picks_file(root / "style_prior" / "audiocaps_tuned_first10_kr-drcap.json",
               {"retriever": "drcap-clap sha256=other", "datastore": "ds-ac"})
    with pytest.raises(SystemExit, match="picks were made on"):
        run(root)
    root, _ = build(tmp_path / "b")
    inputs(root / "runs" / f"{report.K0_RUN}_s42" / "style_prior_audiocaps", "ds-ac")
    with pytest.raises(SystemExit, match="K0's arms are decoded without"):
        run(root)
    root, _ = build(tmp_path / "c")
    folder = root / "runs" / f"{report.K0_RUN}_s1" / "style_prior_audiocaps"
    record = json.loads((folder / "confirm.json").read_text())
    record["tuned"] = str(root / "style_prior" / "clotho_tuned_first10.json")
    (folder / "confirm.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="was made with the picks in .*clotho_tuned_first10.json"):
        run(root)


FIVE = ("42", "1", "2", "3", "4")


def replication(root, **kw):
    record = run(root, seeds=list(FIVE), **kw)
    report.replicate(record, ["42", "1"], ["2", "3", "4"])
    return record


@pytest.mark.parametrize("k0_gain, word", [
    ({"2": 0.05, "3": 0.04, "4": 0.06}, "replicates"),
    ({"2": 0.05, "3": 0.01, "4": 0.06}, "replicates with an exception"),
    ({"2": 0.05, "3": 0.01, "4": 0.02}, "does not replicate"),
])
def test_the_k0_replication_rule_reads_the_new_seeds_one_by_one(tmp_path, k0_gain, word):
    root, made = build(tmp_path, seeds=FIVE, k0_gain={"42": 0.05, "1": 0.05, **k0_gain})
    record = replication(root)
    rep = record["replication"]
    assert rep["k0"]["verdict"] == word
    assert rep["k0"]["meets"] == {s: k0_gain[s] >= 0.03 for s in ("2", "3", "4")}
    assert rep["k0"]["new"]["mean"] == pytest.approx(np.mean([made[("K0", s)] for s in ("2", "3", "4")]))
    assert rep["k0"]["all"]["n"] == 5


def test_the_two_seed_verdicts_stay_those_of_42_and_1(tmp_path):
    """New KR seeds that would pass do not turn 'redundant' into anything else, nor do failing K0 seeds."""
    root, made = build(tmp_path, seeds=FIVE, kr_gain={"42": 0.005, "1": 0.002, "2": 0.05, "3": 0.05, "4": 0.05},
                       k0_gain={"42": 0.05, "1": 0.05, "2": 0.0, "3": 0.0, "4": 0.0})
    record = replication(root)
    assert record["families"]["drcap"]["verdict"] == "redundant" and record["k0"]["verdict"] == "transfers"
    assert record["replication"]["k0"]["verdict"] == "does not replicate"
    kr = record["replication"]["kr"]["drcap"]
    assert set(kr["gain"]) == set(FIVE) and kr["gain"]["2"] == pytest.approx(made[("drcap", "2")])
    assert kr["all"]["sd"] == pytest.approx(np.std([made[("drcap", s)] for s in FIVE], ddof=1))
    assert kr["new"]["mean"] == pytest.approx(np.mean([made[("drcap", s)] for s in ("2", "3", "4")]))
    assert "verdict" not in kr


def test_a_fense_fall_fails_a_new_seed(tmp_path):
    root, _ = build(tmp_path, seeds=FIVE)
    folder = root / "runs" / f"{report.K0_RUN}_s3" / "style_prior_audiocaps"
    record = json.loads((folder / "confirm.json").read_text())
    record["rule"].update(fense_change=-0.02, fense_interval=[-0.03, -0.01], fense_falls=True)
    (folder / "confirm.json").write_text(json.dumps(record))
    rep = replication(root)["replication"]
    assert rep["k0"]["meets"]["3"] is False and rep["k0"]["verdict"] == "replicates with an exception"


def test_a_new_seed_not_confirmed_yet_leaves_it_open(tmp_path):
    root, _ = build(tmp_path, seeds=FIVE)
    (root / "runs" / f"{report.K0_RUN}_s4" / "style_prior_audiocaps" / "confirm.json").unlink()
    (root / "runs" / f"{report.FAMILIES['drcap']}_s2" / "style_prior_audiocaps_ds-ac" / "confirm.json").unlink()
    record = replication(root)
    rep = record["replication"]
    assert rep["k0"]["verdict"] is None and rep["k0"]["meets"]["4"] is None
    assert rep["kr"]["drcap"]["all"] is None and rep["kr"]["drcap"]["new"] is None
    assert "seed 4: no confirm.json for K0 (submit.sh ac-confirm)" in record["missing"]
    assert record["k0"]["verdict"] == "transfers"


def test_main_writes_the_replication_report_apart(tmp_path, capsys):
    root, _ = build(tmp_path, seeds=FIVE)
    report.main(["--scratch", str(root), "--resamples", "200"])
    two = (root / "style_prior" / "stage4_report_first10" / "report.txt").read_text()
    report.main(["--scratch", str(root), "--resamples", "200", "--new_seeds", "2", "3", "4"])
    out = root / "style_prior" / "stage4_report_first10_replication"
    text = (out / "report.txt").read_text()
    assert (root / "style_prior" / "stage4_report_first10" / "report.txt").read_text() == two
    assert "K0-clotho (stage 2's rule, B - A', seeds 42, 1): transfers" in text
    assert "K0-clotho, replication seeds 2, 3, 4 (stage 2's replication rule, picks unchanged): replicates" in text
    assert "KR-drcap, seeds 2, 3, 4 added after the two-seed verdict: no verdict, reported as it is" in text
    assert "=== seed 4: 40 clips" in text and "x0." not in text


@pytest.mark.parametrize("argv, message", [
    (["--seeds", "42", "1", "2"], "the plan's rules read two seeds"),
    (["--new_seeds", "1", "2"], "must be new"),
    (["--new_seeds", "2", "2"], "must be new"),
    (["--new_seeds", "2"], "at least two new seeds"),
])
def test_seed_lists_the_rules_cannot_read_are_refused(tmp_path, argv, message):
    with pytest.raises(SystemExit, match=message):
        report.main(["--scratch", str(tmp_path)] + argv)

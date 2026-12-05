"""Picking the fusion setting on validation: what is compared, what is
written, and what stops it."""
import json

import pytest

from style_prior import tune


def put(folder, name, stem, cider, words=8.0):
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"_{stem}" if stem else ""
    (folder / f"metrics_{name}{suffix}.json").write_text(json.dumps({"CIDEr": cider, "mean_words": words}))
    (folder / f"preds_{name}{suffix}.json").write_text(json.dumps({"0": {"prediction": "a dog barks", "references": []}}))


# CIDEr of every setting on the two runs. The best mean is lm a=0.3 b=0.6 push=-1 (0.270),
# though run 1 alone would take none b=0.6 (0.280) and run 2 alone lm b=0.6 push=-2 (0.290).
GRID = {
    ("base", ""): (0.200, 0.190),
    ("length", "eos-1"): (0.220, 0.215),
    ("length", "eos-2"): (0.230, 0.200),
    ("mask", "alpha0.1"): (0.201, 0.191),
    ("clotho/none", "a0_b0.3"): (0.240, 0.230),
    ("clotho/none", "a0_b0.6"): (0.280, 0.240),
    ("clotho/none", "a0_b0.6_eos-1"): (0.262, 0.262),
    ("clotho/lm", "a0.3_b0.3"): (0.250, 0.240),
    ("clotho/lm", "a0.3_b0.6"): (0.265, 0.263),
    ("clotho/lm", "a0.3_b0.6_eos-1"): (0.270, 0.270),
    ("clotho/lm", "a0.3_b0.6_eos-2"): (0.240, 0.290),
    ("clotho/lm", "a0.3_b0.9"): (0.255, 0.255),
}


def folders(tmp_path, grid=GRID, spec="/clotho/val.csv:val", name="validation"):
    outs = []
    for i, seed in enumerate(("s42", "s1")):
        out = tmp_path / f"c_run_{seed}" / "style_prior_clotho_first10_val"
        out.mkdir(parents=True)
        (out / "inputs.txt").write_text(f"FEAT_DIR=/f\nDATASET=clotho\nSET_{name}={spec}\nDECODING=x\n")
        for (folder, stem), ciders in grid.items():
            if ciders[i] is not None:
                put(out / folder, name, stem, ciders[i], words=7.0 + i)
        outs.append(str(out))
    return outs


def setting(pick):
    return pick["prior"], pick["a"], pick["b"], pick["push"]


def test_the_pick_is_the_best_mean_over_the_runs_not_the_best_of_one(tmp_path):
    record = tune.choose(folders(tmp_path))
    tuned = record["picks"]["tuned"]
    assert setting(tuned) == ("lm", 0.3, 0.6, -1.0)
    assert tuned["cider"] == [0.270, 0.270] and tuned["mean_cider"] == pytest.approx(0.270)
    assert tuned["mean_words"] == pytest.approx(7.5)
    assert record["target"] == "clotho" and record["set"] == "validation" and record["set_spec"] == "/clotho/val.csv:val"
    assert any(note.startswith("on its own, each folder would pick: c_run_s42: prior none, a=0 b=0.6; "
                               "c_run_s1: prior lm, a=0.3 b=0.6 push=-2") for note in record["notes"])


def test_the_other_picks_are_the_best_of_their_kind(tmp_path):
    picks = tune.choose(folders(tmp_path))["picks"]
    assert setting(picks["no_push"]) == ("lm", 0.3, 0.6, 0.0)          # 0.264, above none b=0.6 at 0.260
    assert setting(picks["no_prior"]) == ("none", 0.0, 0.6, -1.0)      # 0.262: with a push, as the tuned one may have
    assert setting(picks["untuned"]) == ("lm", 0.3, 0.3, 0.0)          # whatever it scores
    assert list(picks) == ["tuned", "no_push", "no_prior", "untuned"]


def test_the_length_control_is_tuned_the_same_way_plain_decoding_included(tmp_path):
    assert tune.choose(folders(tmp_path))["length"]["eos_bias"] == -1.0            # 0.2175 against 0.215 and 0.195
    grid = {**GRID, ("length", "eos-1"): (0.180, 0.180), ("length", "eos-2"): (0.170, 0.170)}
    record = tune.choose(folders(tmp_path / "b", grid))
    assert record["length"]["eos_bias"] == 0.0 and record["length"]["cider"] == [0.200, 0.190]


def test_a_tie_goes_to_the_weaker_push_then_the_smaller_weights(tmp_path):
    grid = {key: (0.25, 0.25) if key[0].startswith("clotho") else value for key, value in GRID.items()}
    picks = tune.choose(folders(tmp_path, grid))["picks"]
    assert setting(picks["tuned"]) == ("none", 0.0, 0.3, 0.0)
    assert setting(picks["no_prior"]) == ("none", 0.0, 0.3, 0.0)


def test_a_setting_missing_in_one_run_stops_it_and_says_which(tmp_path):
    grid = {**GRID, ("clotho/lm", "a0.3_b0.9"): (0.255, None), ("length", "eos-2"): (None, 0.2)}
    outs = folders(tmp_path, grid)
    with pytest.raises(SystemExit) as stopped:
        tune.choose(outs)
    message = str(stopped.value)
    assert "2 settings are not decoded for 'validation' in every folder" in message
    assert f"clotho LM, prior lm, a=0.3 b=0.9: not in {outs[1]}" in message
    assert f"length control, eos -2: not in {outs[0]}" in message
    record = tune.choose(outs, incomplete_ok=True)
    assert setting(record["picks"]["tuned"]) == ("lm", 0.3, 0.6, -1.0)
    assert record["grid"]["b"] == [0.3, 0.6] and record["grid"]["eos_bias"] == [-1.0, 0.0]
    assert record["notes"][0].startswith("2 settings are not decoded") and "left out" in record["notes"][0]


def test_a_pick_at_the_edge_of_the_grid_is_pointed_out(tmp_path):
    record = tune.choose(folders(tmp_path))
    assert not any("largest tried" in n or "strongest tried" in n for n in record["notes"])
    grid = {**GRID, ("clotho/lm", "a0.3_b0.9"): (0.30, 0.30), ("length", "eos-2"): (0.24, 0.24)}
    notes = tune.choose(folders(tmp_path / "b", grid))["notes"]
    assert any(n.startswith("the tuned b (0.9) is the largest tried") for n in notes)
    assert any(n.startswith("the length control's best point (eos -2) is the strongest tried") for n in notes)
    grid = {**GRID, ("clotho/lm", "a0.3_b0.6_eos-2"): (0.30, 0.30), ("clotho/lm", "a0.6_b0.6_eos-2"): (0.31, 0.31)}
    notes = tune.choose(folders(tmp_path / "c", grid))["notes"]
    assert any(n.startswith("the tuned push (-2) is the strongest tried") for n in notes)
    assert any(n.startswith("the tuned a (0.6) is the largest tried") for n in notes)


def test_a_pick_at_the_low_edge_of_the_weights_is_pointed_out(tmp_path):
    """Stage 4's plan asks for widening at any edge; a and b can be too small as well as too large."""
    record = tune.choose(folders(tmp_path))
    assert not any("smallest tried" in n for n in record["notes"])
    grid = {**GRID, ("clotho/lm", "a0.6_b0.6_eos-1"): (0.20, 0.20), ("clotho/lm", "a0.3_b0.3_eos1"): (0.33, 0.33)}
    record = tune.choose(folders(tmp_path / "b", grid))
    assert setting(record["picks"]["tuned"]) == ("lm", 0.3, 0.3, 1.0)
    notes = record["notes"]
    assert any(n.startswith("the tuned b (0.3) is the smallest tried: add smaller values") for n in notes)
    assert any(n.startswith("the tuned a (0.3) is the smallest tried") for n in notes)
    assert any(n.startswith("the tuned push (1) is the strongest tried") for n in notes)      # a push that shortens


def test_picks_that_the_grid_does_not_hold_are_said_to_be_missing(tmp_path):
    grid = {key: value for key, value in GRID.items() if key[0] != "clotho/none" and key[1] != "a0.3_b0.3"}
    record = tune.choose(folders(tmp_path, grid))
    assert list(record["picks"]) == ["tuned", "no_push"]
    assert any("no 'no_prior' pick" in n for n in record["notes"]) and any("no 'untuned' pick" in n for n in record["notes"])
    record = tune.choose(folders(tmp_path / "b"), untuned=("none", 0.0, 0.6))
    assert setting(record["picks"]["untuned"]) == ("none", 0.0, 0.6, 0.0)


def test_one_target_lm_at_a_time(tmp_path):
    grid = {**GRID, ("long/lm", "a0.3_b0.3"): (0.9, 0.9)}
    outs = folders(tmp_path, grid)
    with pytest.raises(SystemExit, match="several target LMs \\(clotho, long\\)"):
        tune.choose(outs)
    assert setting(tune.choose(outs, target="clotho")["picks"]["tuned"]) == ("lm", 0.3, 0.6, -1.0)
    assert tune.choose(outs, target="long")["picks"]["tuned"]["mean_cider"] == pytest.approx(0.9)
    with pytest.raises(SystemExit, match="no setting with target LM 'short'"):
        tune.choose(outs, target="short")


def test_what_cannot_be_compared_is_refused(tmp_path):
    outs = folders(tmp_path)
    with pytest.raises(SystemExit, match="given twice"):
        tune.choose([outs[0], outs[0]])
    with pytest.raises(SystemExit, match="no style_prior results"):
        tune.choose([outs[0], str(tmp_path / "nowhere")])
    other = folders(tmp_path / "other", spec="/clotho/test.csv:test")
    with pytest.raises(SystemExit, match="not the same set in every folder"):
        tune.choose([outs[0], other[1]])
    with pytest.raises(SystemExit, match="no evaluation set 'evaluation'"):
        tune.choose(outs, set_name="evaluation")
    controls = {key: value for key, value in GRID.items() if not key[0].startswith("clotho")}
    with pytest.raises(SystemExit, match="no fusion setting"):
        tune.choose(folders(tmp_path / "controls", controls))
    with pytest.raises(SystemExit, match="plain decoding"):
        tune.choose(folders(tmp_path / "nobase", {**GRID, ("base", ""): (0.2, None)}), incomplete_ok=True)


def test_the_length_penalty_results_of_another_job_are_not_candidates(tmp_path):
    outs = folders(tmp_path)
    for out in outs:
        put((tmp_path / out).parent / "decode", "validation", "lp1", 0.99)
    record = tune.choose(outs)
    assert setting(record["picks"]["tuned"]) == ("lm", 0.3, 0.6, -1.0) and len(record["ranking"]) == 8


def test_main_writes_the_picks_once_and_does_not_replace_them_with_others(tmp_path, capsys):
    outs, path = folders(tmp_path), tmp_path / "style" / "tuned.json"
    tune.main([*outs, "--output", str(path)])
    out = capsys.readouterr().out
    record = json.loads(path.read_text())
    assert setting(record["picks"]["tuned"]) == ("lm", 0.3, 0.6, -1.0) and f"written: {path}" in out
    lines = out.splitlines()
    assert any(l.startswith("clotho LM, prior lm, a=0.3 b=0.6 push=-1") and l.endswith("<- tuned")
               and l.split()[7:11] == ["0.270", "0.270", "0.270", "7.50"] for l in lines)
    assert any(l.endswith("<- best without a push") for l in lines)
    assert any(l.endswith("<- fixed before tuning") for l in lines)
    assert any(l.startswith("plain decoding") and l.split()[2:5] == ["0.200", "0.190", "0.195"] for l in lines)
    assert "length control, best point: eos -1  0.220 0.215  mean 0.217" in out
    assert "tuned fusion minus tuned length control, on validation: +0.053" in out

    made = record["made"]
    tune.main([*outs, "--output", str(path)])                           # the same picks again: nothing changes
    assert "already holds these picks" in capsys.readouterr().out and json.loads(path.read_text())["made"] == made
    put(tmp_path / "c_run_s42" / "style_prior_clotho_first10_val" / "clotho" / "lm", "validation", "a0.3_b1.2", 0.5)
    put(tmp_path / "c_run_s1" / "style_prior_clotho_first10_val" / "clotho" / "lm", "validation", "a0.3_b1.2", 0.5)
    with pytest.raises(SystemExit, match="holds other picks"):
        tune.main([*outs, "--output", str(path)])
    assert setting(json.loads(path.read_text())["picks"]["tuned"]) == ("lm", 0.3, 0.6, -1.0)
    tune.main([*outs, "--output", str(path), "--force"])
    assert setting(json.loads(path.read_text())["picks"]["tuned"]) == ("lm", 0.3, 1.2, 0.0)


def test_show_lists_each_setting_once_for_the_job(tmp_path, capsys):
    path = tmp_path / "tuned.json"
    grid = {**GRID, ("clotho/lm", "a0.3_b0.3"): (0.40, 0.40)}          # tuned, no_push and untuned are one setting
    tune.main([*folders(tmp_path, grid), "--output", str(path)])
    capsys.readouterr()
    tune.main(["--show", str(path)])
    assert capsys.readouterr().out.splitlines() == ["fusion clotho lm 0.3 0.3 0", "fusion clotho none 0 0.6 -1",
                                                    "length -1"]
    with pytest.raises(SystemExit, match="--show takes the file alone"):
        tune.main(["somewhere", "--show", str(path)])


def test_without_an_output_nothing_is_written(tmp_path, capsys):
    tune.main(folders(tmp_path))
    assert "not written" in capsys.readouterr().err and not list(tmp_path.rglob("tuned.json"))
    with pytest.raises(SystemExit, match="give the results folders"):
        tune.main([])


@pytest.mark.parametrize("text", ["lm", "lm:0.3", "lm:x:0.3", "other:0.3:0.3", "lm:0.3:0.3:0"])
def test_untuned_has_to_be_a_setting(text):
    with pytest.raises(SystemExit, match="--untuned takes prior:a:b"):
        tune.parse_untuned(text)


def test_untuned_without_a_prior_has_no_a():
    assert tune.parse_untuned("none:0.3:0.6") == ("none", 0.0, 0.6)
    assert tune.parse_untuned("zero:0.3:0.6") == ("zero", 0.3, 0.6)


def test_one_pick_per_retrieval_family(tmp_path):
    """Runs with retrieved captions are tuned with the runs of their own retriever and datastore only,
    and the picks say which family they belong to."""
    outs = folders(tmp_path)
    plain = tune.choose(outs)
    assert "retrieval" not in plain                                       # stage 2's records stay as they were
    for out in outs:
        with open(f"{out}/inputs.txt", "a") as f:
            f.write("DATASET_CACHE_DIR=/c\nDATASTORE=ds-clotho\nRETRIEVER=laion/clap-htsat-unfused\n")
    record = tune.choose(outs)
    assert record["retrieval"] == {"retriever": "laion/clap-htsat-unfused", "datastore": "ds-clotho"}
    text = open(f"{outs[1]}/inputs.txt").read()
    open(f"{outs[1]}/inputs.txt", "w").write(text.replace("RETRIEVER=laion/clap-htsat-unfused", "RETRIEVER=drcap-clap sha256=x"))
    with pytest.raises(SystemExit, match="not decoded with the same retriever and datastore"):
        tune.choose(outs)
    open(f"{outs[1]}/inputs.txt", "w").write("FEAT_DIR=/f\nDATASET=clotho\nSET_validation=/clotho/val.csv:val\nDECODING=x\n")
    with pytest.raises(SystemExit, match="no retrieval"):
        tune.choose(outs)

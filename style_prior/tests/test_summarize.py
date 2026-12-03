"""The results table, and the comparison with the length control."""
import json

import pytest

from style_prior import summarize


def put(folder, name, stem, cider, words, captions=("a dog barks", "rain followed by wind")):
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"_{stem}" if stem else ""
    (folder / f"metrics_{name}{suffix}.json").write_text(json.dumps({"CIDEr": cider, "mean_words": words}))
    (folder / f"preds_{name}{suffix}.json").write_text(json.dumps(
        {str(i): {"prediction": c, "references": []} for i, c in enumerate(captions)}))


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "c_paper_k0_x_s42"
    out = run / "style_prior"
    out.mkdir(parents=True)
    (out / "inputs.txt").write_text("FEAT_DIR=/f\nSET_val=data/val.csv:val\nSET_test=data/test.csv:test\nDECODING=x\n")
    for name, cider, words in (("val", 0.80, 8.0), ("test", 0.70, 8.0)):
        put(out / "base", name, "", cider, words)
        put(out / "length", name, "eos1", cider - 0.04, 6.0)
        put(out / "length", name, "eos-1", cider + 0.02, 10.0)
    put(out / "mask", "val", "alpha0.1", 0.81, 9.0)
    put(out / "mask", "test", "alpha0.1", 0.71, 9.0)
    put(out / "short" / "none", "val", "a0_b0.6", 0.85, 7.0, captions=("a dog", "rain"))
    put(out / "short" / "none", "test", "a0_b0.6", 0.60, 7.0)
    put(out / "long" / "zero", "val", "a0.3_b0.6", 0.75, 9.0)
    put(out / "long" / "zero", "test", "a0.3_b0.6", 0.78, 12.0)       # longer than any control point
    put(out / "long" / "zero", "val", "a0.3_b0.3", 0.79, 8.5)         # only val decoded so far
    put(out / "long" / "lm", "val", "a0.3_b0.6", 0.70, 8.0)
    put(out / "long" / "none", "val", "a0_b0.6", 0.72, 8.0)
    return run


def row(text, label):
    line, = [l for l in text.splitlines() if l.startswith(label)]
    return [cell.split() for cell in line.split("|")[1:]]


def test_table(run):
    text = summarize.table(str(run))
    lines = text.splitlines()
    assert lines[0] == "c_paper_k0_x_s42"
    labels = [l.split("|")[0].strip() for l in lines[3:]]
    assert labels == ["plain decoding", "length control, eos -1", "length control, eos +1",
                      "allowed tokens only, alpha=0.1",
                      "long LM, prior none, a=0 b=0.6",
                      "long LM, prior zero, a=0.3 b=0.3", "long LM, prior zero, a=0.3 b=0.6",
                      "long LM, prior lm, a=0.3 b=0.6",
                      "short LM, prior none, a=0 b=0.6"]
    assert row(text, "plain decoding") == [["0.800", "8.00", "50%"], ["0.700", "8.00", "50%"]]
    assert row(text, "length control, eos +1") == [["0.760", "-0.040", "6.00", "50%"], ["0.660", "-0.040", "6.00", "50%"]]
    # the limit alone: 0.81 at 9 words, where the length control also gives 0.81.
    assert row(text, "allowed tokens only")[0] == ["0.810", "+0.010", "9.00", "50%", "+0.000"]
    # short LM on val: 0.85 at 7 words; the control gives 0.78 there (halfway between 0.76 and 0.80).
    assert row(text, "short LM")[0] == ["0.850", "+0.050", "7.00", "0%", "+0.070"]
    # on test it loses 0.10, and 0.08 of that is beyond what its length explains (the control gives 0.68).
    assert row(text, "short LM")[1] == ["0.600", "-0.100", "7.00", "50%", "-0.080"]
    # long LM on val: 0.75 at 9 words against the control's 0.81.
    assert row(text, "long LM, prior zero, a=0.3 b=0.6")[0] == ["0.750", "-0.050", "9.00", "50%", "-0.060"]
    # 12 words is outside what the control covered: no comparison is made up.
    assert row(text, "long LM, prior zero, a=0.3 b=0.6")[1] == ["0.780", "+0.080", "12.00", "50%"]
    assert row(text, "long LM, prior zero, a=0.3 b=0.3") == [["0.790", "-0.010", "8.50", "50%", "-0.015"], []]


def test_a_fusion_with_a_length_push_is_a_row_of_its_own_read_against_the_length_control(run):
    out = run / "style_prior"
    put(out / "long" / "lm", "val", "a0.3_b0.6_eos-1", 0.86, 9.0)
    put(out / "long" / "lm", "val", "a0.3_b0.6_eos-2", 0.84, 10.0)
    put(out / "long" / "lm", "val", "a0.3_b1.2", 0.83, 8.0)
    text = summarize.table(str(run))
    labels = [l.split("|")[0].strip() for l in text.splitlines() if l.startswith("long LM, prior lm")]
    assert labels == ["long LM, prior lm, a=0.3 b=0.6", "long LM, prior lm, a=0.3 b=0.6 push=-2",
                      "long LM, prior lm, a=0.3 b=0.6 push=-1", "long LM, prior lm, a=0.3 b=1.2"]
    # 0.86 at 9 words, where the length control gives 0.81.
    assert row(text, "long LM, prior lm, a=0.3 b=0.6 push=-1")[0] == ["0.860", "+0.060", "9.00", "50%", "+0.050"]


@pytest.mark.parametrize("stem, a, b, push", [("a0.3_b0.6", 0.3, 0.6, 0.0), ("a0_b1.2_eos-1", 0.0, 1.2, -1.0),
                                              ("a0.6_b0.9_eos0.5", 0.6, 0.9, 0.5)])
def test_fusion_setting_reads_folder_and_file_name(tmp_path, stem, a, b, push):
    assert summarize.fusion_setting(tmp_path / "clotho" / "lm", stem) == {
        "target": "clotho", "prior": "lm", "a": a, "b": b, "push": push}


def test_length_penalty_results_of_the_decode_job_are_shown(run):
    put(run / "decode", "val", "lp0", 0.80, 8.0)
    put(run / "decode", "val", "lp1.5", 0.83, 9.0)
    put(run / "decode", "test", "lp1.5", 0.74, 9.0)
    text = summarize.table(str(run))
    assert row(text, "length penalty 1.5 (decode job)") == [["0.830", "+0.030", "9.00", "50%", "+0.020"],
                                                             ["0.740", "+0.040", "9.00", "50%", "+0.030"]]
    assert row(text, "length penalty 0 (decode job)")[0][:3] == ["0.800", "+0.000", "8.00"]


def test_without_a_length_control_the_column_is_empty_and_says_why(run):
    import shutil
    shutil.rmtree(run / "style_prior" / "length")
    text = summarize.table(str(run))
    assert row(text, "short LM")[0] == ["0.850", "+0.050", "7.00", "0%"]
    assert "no length control decoded" in text


@pytest.mark.parametrize("words, expected", [
    (6.0, 0.76), (7.0, 0.78), (8.0, 0.80), (9.5, 0.815), (10.0, 0.82), (5.9, None), (10.1, None),
])
def test_at_same_length(words, expected):
    control = [(8.0, 0.80), (6.0, 0.76), (10.0, 0.82)]
    got = summarize.at_same_length(control, words)
    assert got is None if expected is None else got == pytest.approx(expected)


def test_at_same_length_needs_two_points():
    assert summarize.at_same_length([(8.0, 0.8)], 8.0) is None
    assert summarize.at_same_length([(8.0, 0.8), (8.0, 0.8)], 8.0) is None


def test_main_writes_summary_and_handles_several_runs(run, tmp_path, capsys):
    summarize.main([str(run) + "/", str(run)])
    printed = capsys.readouterr().out
    assert printed.count("c_paper_k0_x_s42") == 2
    assert (run / "style_prior" / "summary.txt").read_text() == summarize.table(str(run))
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no style_prior results"):
        summarize.main([str(tmp_path / "empty")])

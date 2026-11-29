"""CIDEr by reference style: the groups, the per-clip scores, the bootstrap and the table."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pycocoevalcap.cider.cider import Cider

from style_prior import by_style, summarize

REPO = Path(__file__).resolve().parent.parent.parent
SOUNDS = ["a dog barks", "rain falls hard", "a man speaks", "birds chirp nearby", "an engine idles",
          "a door closes", "water drips slowly", "a cat meows", "wind blows outside", "a bell rings"]
STYLES = ["long"] * 16 + ["short"] * 16 + ["other"] * 8


def plain_tokenize(gts, res):
    """Stands in for the PTB tokenizer (Java): lower case, full stops dropped."""
    clean = lambda d: {k: [" ".join(str(c).lower().replace(".", " ").split()) for c in v] for k, v in d.items()}
    return clean(gts), clean(res)


@pytest.fixture(autouse=True)
def no_java(monkeypatch):
    monkeypatch.setattr(by_style, "tokenize", plain_tokenize)


def sounds(i):
    return SOUNDS[i % 10], SOUNDS[(3 * i + 1) % 10]


def references(i, style):
    a, b = sounds(i)
    long = [f"{a} followed by {b} take {j}" for j in range(5)]
    short = [f"{a} take {j}." for j in range(5)]
    middle = [f"{a} while {b} nearby {j}" for j in range(5)]
    return {"long": long, "short": short, "other": long[:2] + short[:2] + middle[:1]}[style]


def captions(make):
    """{clip: prediction entry} for the 40 made-up clips; make(i, style) -> caption."""
    return {f"clip{i:02d}": {"references": references(i, style), "prediction": make(i, style)}
            for i, style in enumerate(STYLES)}


SETTINGS = {       # (folder, stem): caption of clip i
    ("base", ""): lambda i, style: sounds(i)[0],
    ("length", "eos1"): lambda i, style: " ".join(sounds(i)[0].split()[:2]),
    ("length", "eos-1"): lambda i, style: sounds(i)[0] + " today",
    ("length", "eos-2"): lambda i, style: sounds(i)[0] + " today and here again",
    # Right for clips with long references, wrong for the others.
    ("long/lm", "a0.3_b0.3"): lambda i, style: (f"{sounds(i)[0]} followed by {sounds(i)[1]}" if style == "long"
                                                else "silence followed by silence"),
    # Longer than anything the length control produced.
    ("long/lm", "a0.3_b0.6"): lambda i, style: sounds(i)[0] + " one two three four five six seven eight nine",
    ("short/none", "a0_b0.3"): lambda i, style: sounds(i)[0] + (" take 0" if style == "short" else ""),
}


def put(folder, name, stem, preds, cider=None):
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"_{stem}" if stem else ""
    (folder / f"preds_{name}{suffix}.json").write_text(json.dumps(preds))
    if cider is None:
        gts, res = plain_tokenize({k: v["references"] for k, v in preds.items()},
                                  {k: [v["prediction"]] for k, v in preds.items()})
        cider, _ = Cider().compute_score(gts, res)
    words = sum(len(v["prediction"].split()) for v in preds.values()) / len(preds)
    (folder / f"metrics_{name}{suffix}.json").write_text(json.dumps({"CIDEr": float(cider), "mean_words": words}))


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "c_paper_k0_x_s42"
    out = run / "style_prior"
    out.mkdir(parents=True)
    (out / "inputs.txt").write_text("FEAT_DIR=/f\nSET_test=data/test.csv:test\nDECODING=x\n")
    for (folder, stem), make in SETTINGS.items():
        put(out / folder, "test", stem, captions(make))
    return run


def rows(record, group, name="test"):
    return {r["label"]: r for r in record["sets"][name]["groups"][group]["rows"]}


# ---------- the groups ----------

def test_a_clip_takes_the_style_of_more_than_half_of_its_references():
    long = "a man speaks followed by a dog barking"
    short = "a dog barks"
    middle = "a man speaks while a dog is barking nearby"          # 9 words, no sequence word
    assert by_style.reference_style([long] * 3 + [short] * 2) == "long"
    assert by_style.reference_style([short] * 3 + [long] * 2) == "short"
    assert by_style.reference_style([long] * 2 + [short] * 2 + [middle]) == "other"
    assert by_style.reference_style([long, short]) == "other"       # exactly half is not more than half
    assert by_style.reference_style([" a dog barks \n"] * 5) == "short"
    assert by_style.reference_style(["one two three four five six seven eight nine ten eleven"] * 5) == "long"


def test_the_groups_are_those_of_the_made_up_clips(run):
    record = by_style.analyse(str(run), resamples=200)
    groups = record["sets"]["test"]["groups"]
    assert {g: groups[g]["n_clips"] for g in by_style.GROUPS} == {"all": 40, "long": 16, "short": 16, "other": 8}
    assert record["sets"]["test"]["n_clips"] == 40


# ---------- per-clip scores ----------

def test_clip_scores_average_to_the_corpus_cider_and_follow_the_order_of_the_file():
    preds = captions(SETTINGS[("long/lm", "a0.3_b0.3")])
    cider, words = by_style.clip_scores(preds)
    gts, res = plain_tokenize({k: v["references"] for k, v in preds.items()},
                              {k: [v["prediction"]] for k, v in preds.items()})
    corpus, per_clip = Cider().compute_score(gts, res)
    assert cider.mean() == pytest.approx(corpus, abs=1e-12)
    assert np.allclose(cider, per_clip)
    assert list(words) == [len(v["prediction"].split()) for v in preds.values()]
    # The same clips in another order give the same score for each clip.
    backwards = dict(reversed(list(preds.items())))
    assert np.allclose(by_style.clip_scores(backwards)[0], cider[::-1])
    # Right for the long-reference clips, wrong for the others.
    assert cider[:16].min() > cider[16:].max()


@pytest.mark.skipif(shutil.which("java") is None, reason="the PTB tokenizer needs Java")
def test_with_the_real_tokenizer_the_mean_is_what_score_predictions_reports(tmp_path, monkeypatch):
    monkeypatch.undo()                                   # the real by_style.tokenize
    preds = captions(SETTINGS[("long/lm", "a0.3_b0.3")])
    (tmp_path / "preds.json").write_text(json.dumps(preds))
    subprocess.run([sys.executable, str(REPO / "score_predictions.py"), "--predictions", str(tmp_path / "preds.json"),
                    "--output", str(tmp_path / "metrics.json"), "--skip_meteor", "--skip_spice"],
                   check=True, capture_output=True, cwd=REPO)
    stored = json.loads((tmp_path / "metrics.json").read_text())["CIDEr"]
    assert by_style.clip_scores(preds)[0].mean() == pytest.approx(stored, abs=1e-9)


# ---------- the length control ----------

def test_control_at_reads_the_line_between_the_two_nearest_points():
    points = [(6.0, 0.76), (8.0, 0.80), (10.0, 0.82)]
    xs, ys = np.array([[8.0, 10.0, 6.0]]), np.array([[0.80, 0.82, 0.76]])       # in any order
    for words in (6.0, 6.5, 7.0, 8.0, 9.5, 10.0):
        assert by_style.control_at(np.array([words]), xs, ys)[0] == pytest.approx(
            summarize.at_same_length(points, words))
    for words in (5.99, 10.01):
        assert np.isnan(by_style.control_at(np.array([words]), xs, ys)[0])
        assert summarize.at_same_length(points, words) is None
    assert np.isnan(by_style.control_at(np.array([7.0]), xs[:, :1], ys[:, :1])[0])       # one point is no line


def test_control_at_works_row_by_row():
    xs = np.array([[6.0, 8.0], [8.0, 6.0], [1.0, 2.0]])
    ys = np.array([[0.70, 0.80], [0.90, 0.50], [0.10, 0.20]])
    got = by_style.control_at(np.array([7.0, 7.0, 7.0]), xs, ys)
    assert got[0] == pytest.approx(0.75) and got[1] == pytest.approx(0.70) and np.isnan(got[2])


# ---------- the bootstrap ----------

def test_the_interval_of_a_change_is_that_of_a_mean_of_paired_differences():
    rng = np.random.default_rng(1)
    n = 400
    base = rng.normal(0.7, 0.3, n)
    other = base + rng.normal(0.05, 0.2, n)
    scored = [{"kind": "base", "label": "plain", "cider": base, "words": np.full(n, 6.0)},
              {"kind": "fusion", "label": "other", "cider": other, "words": np.full(n, 6.0)},
              {"kind": "fusion", "label": "same", "cider": base.copy(), "words": np.full(n, 6.0)}]
    plain, changed, same = by_style.group_rows(scored, np.arange(n), 4000, np.random.default_rng(0))
    assert "change" not in plain and plain["cider"] == pytest.approx(base.mean())
    difference = other - base
    assert changed["change"] == pytest.approx(difference.mean())
    half_width = 1.96 * difference.std(ddof=1) / np.sqrt(n)
    low, high = changed["change_interval"]
    assert low == pytest.approx(difference.mean() - half_width, abs=0.15 * half_width)
    assert high == pytest.approx(difference.mean() + half_width, abs=0.15 * half_width)
    # Far narrower than if the two settings were resampled apart: the clips are paired.
    assert high - low < 0.5 * 1.96 * 2 * np.sqrt(base.var() + other.var()) / np.sqrt(n)
    assert same["change"] == 0 and same["change_interval"] == [0.0, 0.0]


def test_a_group_uses_its_own_clips_only():
    n = 30
    cider = np.arange(n, dtype=float)
    scored = [{"kind": "base", "label": "plain", "cider": cider, "words": np.full(n, 6.0)},
              {"kind": "fusion", "label": "other", "cider": cider + np.where(np.arange(n) < 10, 1.0, -5.0),
               "words": np.full(n, 6.0)}]
    _, row = by_style.group_rows(scored, np.arange(10), 500, np.random.default_rng(0))
    assert row["cider"] == pytest.approx(cider[:10].mean() + 1.0)
    assert row["change"] == pytest.approx(1.0) and row["change_interval"] == pytest.approx([1.0, 1.0])


def test_vs_length_is_measured_on_the_groups_own_length_control():
    n = 20
    words = lambda w: np.full(n, float(w))
    flat = lambda c: np.full(n, float(c))
    first = np.arange(n) < 10              # the control gains with length in the first half only
    scored = [{"kind": "base", "label": "plain", "cider": flat(0.5), "words": words(6)},
              {"kind": "length", "label": "longer", "cider": np.where(first, 0.9, 0.5), "words": words(8)},
              {"kind": "fusion", "label": "lm", "cider": flat(0.8), "words": words(7)},
              {"kind": "length", "label": "shorter", "cider": flat(0.3), "words": words(4)}]
    in_first = by_style.group_rows(scored, np.flatnonzero(first), 300, np.random.default_rng(0))[2]
    in_second = by_style.group_rows(scored, np.flatnonzero(~first), 300, np.random.default_rng(0))[2]
    assert in_first["vs_length"] == pytest.approx(0.8 - 0.7)          # the control gives 0.7 at 7 words
    assert in_second["vs_length"] == pytest.approx(0.8 - 0.5)
    assert in_first["vs_length_interval"] == pytest.approx([0.1, 0.1])
    assert "vs_length" not in by_style.group_rows(scored, np.arange(n), 300, np.random.default_rng(0))[1]


def test_vs_length_is_paired_with_the_control_in_every_resample():
    rng = np.random.default_rng(2)
    n = 60
    cider, length = rng.normal(0.7, 0.3, n), rng.integers(6, 11, n).astype(float)
    scored = [{"kind": "base", "label": "plain", "cider": cider - 0.2, "words": length - 3},
              {"kind": "length", "label": "longer", "cider": cider, "words": length},
              {"kind": "fusion", "label": "the longer control again", "cider": cider.copy(), "words": length.copy()}]
    row = by_style.group_rows(scored, np.arange(n), 500, np.random.default_rng(0))[2]
    # Drawn apart from the control, the same captions would differ from it by chance in every resample.
    assert row["vs_length"] == pytest.approx(0, abs=1e-12)
    assert row["vs_length_interval"] == pytest.approx([0, 0], abs=1e-12)


# ---------- a whole results folder ----------

def test_over_all_clips_the_numbers_are_those_of_the_summary_table(run):
    record = by_style.analyse(str(run), resamples=300)
    summary = summarize.table(str(run))
    mine = rows(record, "all")
    assert len(mine) == len(SETTINGS)
    for label, r in mine.items():
        line, = [l for l in summary.splitlines() if l.startswith(label)]
        cells = line.split("|")[1].split()
        assert cells[0] == f"{r['cider']:.3f}"
        if r["kind"] == "base":
            assert cells[1] == f"{r['words']:.2f}" and "change" not in r
            continue
        assert cells[1] == f"{r['change']:+.3f}" and cells[2] == f"{r['words']:.2f}"
        assert (len(cells) == 5) == ("vs_length" in r)
        if "vs_length" in r:
            assert cells[4] == f"{r['vs_length']:+.3f}"
    assert "vs_length" in mine["short LM, prior none, a=0 b=0.3"]
    assert "vs_length" not in mine["long LM, prior lm, a=0.3 b=0.6"]          # longer than the control
    assert "vs_length" not in mine["length control, eos -1"]


def test_a_gain_on_the_long_reference_clips_shows_there_and_not_overall(run):
    record = by_style.analyse(str(run), resamples=2000)
    label = "long LM, prior lm, a=0.3 b=0.3"
    overall, long, short = (rows(record, g)[label] for g in ("all", "long", "short"))
    assert long["change"] > 0.5 and long["change_interval"][0] > 0
    assert short["change"] < -0.5 and short["change_interval"][1] < 0
    assert overall["change"] < 0
    # The groups are a partition, so their means average to the mean over all clips.
    groups = record["sets"]["test"]["groups"]
    for setting in rows(record, "all"):
        weighted = sum(groups[g]["n_clips"] * rows(record, g)[setting]["cider"] for g in ("long", "short", "other"))
        assert weighted / 40 == pytest.approx(rows(record, "all")[setting]["cider"])
    # Every interval holds its own estimate.
    for g in by_style.GROUPS:
        for r in groups[g]["rows"]:
            for key in ("change", "vs_length"):
                if f"{key}_interval" in r:
                    low, high = r[f"{key}_interval"]
                    assert low - 1e-9 <= r[key] <= high + 1e-9


def test_the_same_seed_gives_the_same_intervals(run):
    first, again = by_style.analyse(str(run), resamples=300, seed=3), by_style.analyse(str(run), resamples=300, seed=3)
    other = by_style.analyse(str(run), resamples=300, seed=4)
    assert first == again
    label = "short LM, prior none, a=0 b=0.3"
    assert rows(first, "all")[label]["change"] == rows(other, "all")[label]["change"]
    assert rows(first, "all")[label]["change_interval"] != rows(other, "all")[label]["change_interval"]


def test_no_interval_where_the_resamples_leave_the_length_control(run):
    out = run / "style_prior"
    # The longest control's captions, with one clip a word longer and two a word shorter: just inside
    # the control on these 40 clips, outside whenever the first of them is drawn more often.
    preds = captions(SETTINGS[("length", "eos-2")])
    preds["clip00"]["prediction"] += " more"
    for clip in ("clip01", "clip02"):
        preds[clip]["prediction"] = " ".join(preds[clip]["prediction"].split()[:-1])
    put(out / "mask", "test", "alpha0.1", preds)
    record = by_style.analyse(str(run), resamples=2000)
    row = rows(record, "all")["allowed tokens only, alpha=0.1"]
    assert "vs_length" in row and "vs_length_interval" not in row
    text = by_style.table(record)
    line, = [l for l in text.split("test, all clips")[1].split("\n\n")[0].splitlines()
             if l.startswith("allowed tokens only")]
    assert line.rstrip().endswith("*")
    assert "* no interval" in text


def test_stops_when_its_scoring_is_not_that_of_the_stored_metrics(run):
    folder = run / "style_prior" / "short" / "none"
    put(folder, "test", "a0_b0.3", captions(SETTINGS[("short/none", "a0_b0.3")]), cider=0.5)
    with pytest.raises(SystemExit, match="differs from score_predictions.py"):
        by_style.analyse(str(run), resamples=200)


def test_stops_when_a_setting_holds_other_clips_or_references(run):
    preds = captions(SETTINGS[("short/none", "a0_b0.3")])
    del preds["clip39"]
    put(run / "style_prior" / "short" / "none", "test", "a0_b0.3", preds)
    with pytest.raises(SystemExit, match="clips and references of plain decoding"):
        by_style.analyse(str(run), resamples=200)


def test_a_length_penalty_result_with_other_clips_is_left_out_with_a_note(run, capsys):
    full = captions(lambda i, style: sounds(i)[0] + " today")
    put(run / "decode", "test", "lp1", full)
    fewer = dict(list(full.items())[:-1])
    put(run / "decode", "test", "lp2", fewer)
    record = by_style.analyse(str(run), resamples=200)
    labels = list(rows(record, "all"))
    assert "length penalty 1 (decode job)" in labels and "length penalty 2 (decode job)" not in labels
    assert "vs_length" in rows(record, "all")["length penalty 1 (decode job)"]
    assert "preds_test_lp2.json does not hold the clips" in capsys.readouterr().err


def test_stops_without_plain_decoding_or_results(run, tmp_path):
    (run / "style_prior" / "base" / "preds_test.json").unlink()
    with pytest.raises(SystemExit, match="no plain decoding for test"):
        by_style.analyse(str(run), resamples=200)
    with pytest.raises(SystemExit, match="no style_prior results"):
        by_style.analyse(str(tmp_path / "nothing"), resamples=200)


def test_a_setting_without_captions_for_a_set_is_left_out_of_it(run):
    (run / "style_prior" / "inputs.txt").write_text("SET_val=data/val.csv:val\nSET_test=data/test.csv:test\n")
    out = run / "style_prior"
    put(out / "base", "val", "", captions(SETTINGS[("base", "")]))
    put(out / "length", "val", "eos1", captions(SETTINGS[("length", "eos1")]))
    record = by_style.analyse(str(run), resamples=200)
    assert list(record["sets"]) == ["val", "test"]
    assert list(rows(record, "all", "val")) == ["plain decoding", "length control, eos +1"]
    assert len(rows(record, "all", "test")) == len(SETTINGS)


# ---------- the table and the command ----------

def test_table(run):
    text = by_style.table(by_style.analyse(str(run), resamples=300))
    lines = text.splitlines()
    assert lines[0] == "c_paper_k0_x_s42"
    assert "11 words or more" in lines[1] and "7 words or fewer" in lines[2]
    assert "300 resamples" in lines[4]
    headers = [l for l in lines if l.startswith("test, ")]
    assert headers == ["test, all clips: 40 of 40", "test, long-reference clips: 16 of 40",
                       "test, short-reference clips: 16 of 40", "test, other clips: 8 of 40"]
    block = text.split("test, long-reference clips: 16 of 40\n")[1].split("\n\n")[0].splitlines()
    assert block[0].split() == ["setting", "CIDEr", "words", "change", "95%", "interval", "vs", "length", "95%",
                                "interval"]
    assert [l.split("  ")[0] for l in block[1:]] == [
        "plain decoding", "length control, eos -2", "length control, eos -1", "length control, eos +1",
        "long LM, prior lm, a=0.3 b=0.3", "long LM, prior lm, a=0.3 b=0.6", "short LM, prior none, a=0 b=0.3"]
    assert len(block[1].split()) == 4                                    # plain decoding: CIDEr and words only
    control = [l for l in block if l.startswith("length control, eos -1")][0]
    assert len(control.split("[")) == 2                                  # a change with its interval, no vs length
    fusion = [l for l in block if l.startswith("short LM, prior none, a=0 b=0.3")][0]
    assert len(fusion.split("[")) == 3                                   # both, each with an interval
    longer = [l for l in block if l.startswith("long LM, prior lm, a=0.3 b=0.6")][0]
    assert len(longer.split("[")) == 2                                   # longer than the control: no vs length
    assert "* no interval" not in text


def test_main_writes_the_table_and_the_numbers(run, capsys):
    by_style.main([str(run), "--resamples", "200"])
    printed = capsys.readouterr().out
    out = run / "style_prior"
    assert (out / "by_style.txt").read_text() == printed
    record = json.loads((out / "by_style.json").read_text())
    assert record["resamples"] == 200 and record["seed"] == 0
    assert record["sets"]["test"]["groups"]["long"]["n_clips"] == 16
    # Its own files do not turn up as settings on a second run, nor in the summary table.
    by_style.main([str(run), "--resamples", "200", "--no_write"])
    assert capsys.readouterr().out == printed
    assert "by_style" not in summarize.table(str(run))


def test_main_refuses_what_it_cannot_do(run):
    with pytest.raises(SystemExit, match="single run"):
        by_style.main([str(run), str(run), "--output_dir", str(run / "style_prior")])
    with pytest.raises(SystemExit, match="100 or more"):
        by_style.main([str(run), "--resamples", "10"])
    (run / "style_prior" / "inputs.txt").unlink()
    with pytest.raises(SystemExit, match="no style_prior results"):
        by_style.main([str(run)])

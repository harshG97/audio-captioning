"""aac-metrics scores: what aac_scores stores, how aac_check sets them against the
project's own CIDEr and FENSE, the new tables, and the CPU job. aac-metrics is
not installed here: a stand-in package with the same entry point takes its place."""
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from style_prior import aac_check, aac_scores, by_style, confirm, fense
from style_prior.tests.test_fense import EndsBadly, REFS, Words, captions, metrics_for, run, tokenized  # noqa: F401

REPO = Path(__file__).resolve().parent.parent.parent

STAND_IN = '''
"""Stands in for aac-metrics: evaluate() with the same arguments and the same kind of output.
The metrics are simple, known functions of the words, so the tests can check what is stored."""
import json, math, os
import numpy as np
from pycocoevalcap.cider.cider import Cider

__version__ = "0.0-stand-in"
CALLS = []


def _check_java():
    from aac_metrics.utils.checks import check_java_path
    if not check_java_path("java"):
        raise RuntimeError("Java must be 8 to 13")


def _clean(text):
    return " ".join(str(text).lower().replace(".", " ").replace(",", " ").split())


def evaluate(candidates, mult_references, preprocess=True, metrics="default", device="cpu", cache_path=None,
             java_path=None, verbose=0):
    _check_java()
    CALLS.append({"n": len(candidates), "metrics": list(metrics), "device": device, "preprocess": preprocess})
    if os.environ.get("STAND_IN_LOG"):
        with open(os.environ["STAND_IN_LOG"], "a") as f:
            f.write(json.dumps(CALLS[-1]) + "\\n")
    cands = [_clean(c) for c in candidates]
    refs = [[_clean(r) for r in rs] for rs in mult_references]
    keys = [str(i) for i in range(len(cands))]
    _, cider = Cider().compute_score({k: r for k, r in zip(keys, refs)}, {k: [c] for k, c in zip(keys, cands)})
    cider = np.asarray(cider, dtype=float)
    spice = np.array([len(set(c.split()) & set(" ".join(r).split())) / max(len(set(c.split())), 1)
                      for c, r in zip(cands, refs)])
    fer = np.array([1.0 if c.split()[-1:] == ["then"] else 0.0 for c in cands])

    def cosine(a, b):
        a, b = set(a.split()), set(b.split())
        return len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.0
    sbert = np.array([np.mean([cosine(c, x) for x in r]) for c, r in zip(cands, refs)])
    sbert = sbert + float(os.environ.get("STAND_IN_SBERT_SHIFT", "0"))
    meteor = np.array([len(c.split()) / (len(c.split()) + 5) for c in cands])
    spider = (cider + spice) / 2
    sents = {"meteor": meteor, "cider_d": cider, "spice": spice, "spider": spider, "fer": fer,
             "spider_fl": spider * (1 - 0.9 * fer), "sbert_sim": sbert, "fense": sbert * (1 - 0.9 * fer)}
    corpus = {k: np.float64(v.mean()) for k, v in sents.items()}
    corpus["meteor"] = np.float64(meteor.mean() + 0.001)      # pooled counts: not the mean over clips
    return corpus, sents
'''


CHECKS = '''
"""Stands in for aac_metrics.utils.checks: how the package reads and checks the Java version."""
import os
from packaging.version import Version


def _get_java_version(java_path):
    return os.environ.get("STAND_IN_JAVA", "11.0.33.1-internal")      # conda-forge's Java names itself so


def _check_java_version(version_str, min_major, max_major):
    version = Version(version_str)
    if version.major == 1 and version.minor <= 8:      # Java 8 and older name themselves 1.8 and so on
        version = Version(".".join(map(str, (version.minor, version.micro, 0))))
    return Version(f"{min_major}.0.0") <= version < Version(f"{max_major + 1}.0.0")


def check_java_path(java_path):
    return _check_java_version(_get_java_version(str(java_path)), 8, 13)
'''


def write_stand_in(folder):
    (folder / "aac_metrics" / "utils").mkdir(parents=True)
    (folder / "aac_metrics" / "__init__.py").write_text(STAND_IN)
    (folder / "aac_metrics" / "utils" / "__init__.py").write_text("")
    (folder / "aac_metrics" / "utils" / "checks.py").write_text(CHECKS)


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    folder = tmp_path / "stand_in"
    write_stand_in(folder)
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, "aac_metrics", raising=False)
    module = importlib.import_module("aac_metrics")
    for name in ("aac_metrics.utils", "aac_metrics.utils.checks"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield module
    for name in ("aac_metrics", "aac_metrics.utils", "aac_metrics.utils.checks"):
        sys.modules.pop(name, None)


def results(run):
    return run / "style_prior"


def fense_scores(run, shift=None):
    """The project's FENSE files with what the stand-in computes, so the two agree (or, with shift, not)."""
    words, out = Words(), results(run)
    for path in sorted(out.rglob("preds_*.json")):
        stem = path.stem[len("preds_test"):].lstrip("_")
        preds = json.loads(path.read_text())
        sbert, prob = fense.Scorer(words, EndsBadly()).parts(preds)
        if shift and shift[0] == stem:
            sbert = sbert + shift[1]
        fense.write_score(path.parent, "test", stem, preds, sbert, prob)


# ---------- aac_scores ----------

def test_every_captions_file_gets_its_scores_next_to_it_once(run, stand_in, capsys):
    out = results(run)
    aac_scores.main([str(out)])
    printed = capsys.readouterr().out
    assert printed.startswith("aac-metrics 0.0-stand-in; metrics: meteor, spider_fl, fense")
    written = sorted(str(p.relative_to(out)) for p in out.rglob("aac_*.json"))
    assert written == ["base/aac_test.json", "clotho/lm/aac_test_a0.3_b0.6.json", "clotho/lm/aac_test_a0.3_b0.6_eos-1.json",
                       "length/aac_test_eos-1.json", "length/aac_test_eos-2.json"]
    assert [c["metrics"] for c in stand_in.CALLS] == [["meteor", "spider_fl", "fense"]] * 5
    assert all(c["preprocess"] is True and c["device"] == "cpu" and c["n"] == 6 for c in stand_in.CALLS)
    record = json.loads((out / "clotho" / "lm" / "aac_test_a0.3_b0.6.json").read_text())
    preds = json.loads((out / "clotho" / "lm" / "preds_test_a0.3_b0.6.json").read_text())
    assert record["captions"] == fense.captions_key(preds) == aac_scores.captions_key(preds)
    assert record["aac_metrics"] == "0.0-stand-in" and record["n_clips"] == 6 and list(record["clips"]) == list(preds)
    # "a dog barks" against "dog barks" and "a dog barks loudly"
    assert record["clips"]["c0"]["sbert_sim"] == pytest.approx((2 / math.sqrt(6) + 3 / math.sqrt(12)) / 2)
    assert record["clips"]["c0"]["spice"] == 1.0 and record["corpus"]["meteor"] == pytest.approx(3 / 8 + 0.001)
    assert "cider_d" in printed and "(6 clips" in printed
    aac_scores.main([str(out)])                                     # again: nothing to do
    assert len(stand_in.CALLS) == 5 and capsys.readouterr().out.count("skip ") == 5
    aac_scores.main([str(out), "--force"])
    assert len(stand_in.CALLS) == 10


def test_new_captions_under_an_old_name_are_scored_again(run, stand_in):
    out = results(run)
    aac_scores.main([str(out)])
    path = out / "length" / "preds_test_eos-1.json"
    path.write_text(json.dumps(captions(lambda w, v: f"{w} {v}")))
    aac_scores.main([str(out)])
    assert len(stand_in.CALLS) == 6
    assert json.loads((out / "length" / "aac_test_eos-1.json").read_text())["clips"]["c0"]["spice"] == 1.0


def test_a_try_writes_nothing(run, stand_in, capsys):
    aac_scores.main([str(results(run)), "--limit", "3"])
    assert "try on 3 clips" in capsys.readouterr().out and not list(run.rglob("aac_*.json"))
    assert stand_in.CALLS == [{"n": 3, "metrics": ["meteor", "spider_fl", "fense"], "device": "cpu", "preprocess": True}]
    with pytest.raises(SystemExit, match="--limit takes 2 or more"):
        aac_scores.main([str(results(run)), "--limit", "1"])


def test_torch_tensors_are_stored_as_numbers(run, stand_in, monkeypatch):
    import torch
    plain = stand_in.evaluate

    def as_torch(*args, **kwargs):
        corpus, sents = plain(*args, **kwargs)
        return {k: torch.tensor(v) for k, v in corpus.items()}, {k: torch.tensor(v) for k, v in sents.items()}
    monkeypatch.setattr(stand_in, "evaluate", as_torch)
    aac_scores.main([str(results(run))])
    record = json.loads((results(run) / "base" / "aac_test.json").read_text())
    assert isinstance(record["corpus"]["fense"], float) and isinstance(record["clips"]["c0"]["spice"], float)


def test_what_it_cannot_do(tmp_path, run, stand_in, monkeypatch):
    with pytest.raises(SystemExit, match="no folder"):
        aac_scores.main([str(tmp_path / "nowhere")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="holds no captions files"):
        aac_scores.main([str(tmp_path / "empty")])

    def short(candidates, mult_references, **kwargs):
        return {"fense": 0.5}, {"fense": np.zeros(len(candidates) - 1)}
    monkeypatch.setattr(stand_in, "evaluate", short)
    with pytest.raises(SystemExit, match="gave 5 values of fense for 6 clips"):
        aac_scores.main([str(results(run))])


def test_without_the_package_it_says_where_to_run(run, monkeypatch):
    monkeypatch.setitem(sys.modules, "aac_metrics", None)
    with pytest.raises(SystemExit, match="aac_metrics is not installed here"):
        aac_scores.main([str(results(run))])


# ---------- aac_check ----------

def test_the_project_and_the_package_agree_when_they_compute_the_same(run, stand_in):
    metrics_for(run)
    fense_scores(run)
    aac_scores.main([str(results(run))])
    record = aac_check.analyse(str(results(run)), resamples=200)
    result = record["sets"]["test"]
    assert [r["label"] for r in result["agreement"]] == [
        "plain decoding", "length control, eos -2", "length control, eos -1", "clotho LM, prior lm, a=0.3 b=0.6",
        "clotho LM, prior lm, a=0.3 b=0.6 push=-1"]
    for row in result["agreement"]:
        assert row["cider"] == pytest.approx(row["cider_aac"], abs=1e-9) and row["cider_clip"] < 1e-9
        assert row["fense"] == pytest.approx(row["fense_aac"], abs=1e-6) and row["flips"] == 0
    verdict = result["verdict"]
    assert verdict["cider_same"] and verdict["fense_same"] and verdict["flip_clips"] == 30
    text = aac_check.table(record)
    assert "the project's CIDEr is aac-metrics' CIDEr-D" in text and "the port agrees with aac-metrics" in text


def test_a_port_that_drifts_is_called_out(run, stand_in):
    metrics_for(run)
    fense_scores(run, shift=("a0.3_b0.6", 0.02))
    aac_scores.main([str(results(run))])
    result = aac_check.analyse(str(results(run)), resamples=200)["sets"]["test"]
    row = next(r for r in result["agreement"] if r["label"] == "clotho LM, prior lm, a=0.3 b=0.6")
    assert row["fense"] - row["fense_aac"] == pytest.approx(0.02, abs=1e-6) and row["fense_clip"] == pytest.approx(0.02, abs=1e-6)
    assert not result["verdict"]["fense_same"] and result["verdict"]["cider_same"]
    assert "THEY DIFFER; quote aac-metrics' FENSE" in aac_check.table(aac_check.analyse(str(results(run)), resamples=200))


def test_a_different_fluency_decision_is_counted(run, stand_in, monkeypatch):
    metrics_for(run)
    fense_scores(run)
    plain = stand_in.evaluate

    def stricter(candidates, mult_references, **kwargs):
        corpus, sents = plain(candidates, mult_references, **kwargs)
        sents["fer"] = np.ones_like(sents["fer"])
        return corpus, sents
    monkeypatch.setattr(stand_in, "evaluate", stricter)
    aac_scores.main([str(results(run))])
    result = aac_check.analyse(str(results(run)), resamples=200)["sets"]["test"]
    flips = {r["label"]: r["flips"] for r in result["agreement"]}
    assert flips["plain decoding"] == 6 and flips["length control, eos -2"] == 0      # those end in "then"
    assert not result["verdict"]["fense_same"]


def test_the_new_tables_read_against_plain_decoding_and_the_length_control(run, stand_in):
    metrics_for(run)
    aac_scores.main([str(results(run))])
    record = aac_check.analyse(str(results(run)), resamples=300)
    tables = record["sets"]["test"]["tables"]
    assert list(tables) == ["spice", "meteor", "spider", "spider_fl"]
    spice = {r["label"]: r for r in tables["spice"]}
    assert spice["plain decoding"]["score"] == pytest.approx(1.0)   # one word, always in the references
    assert spice["clotho LM, prior lm, a=0.3 b=0.6"]["score"] == pytest.approx(1.0)
    assert spice["length control, eos -1"]["score"] == pytest.approx(1.0)
    assert spice["length control, eos -2"]["score"] == pytest.approx(0.5)
    assert spice["clotho LM, prior lm, a=0.3 b=0.6"]["change"] == pytest.approx(0.0, abs=1e-12)
    meteor = {r["label"]: r for r in tables["meteor"]}
    assert meteor["plain decoding"]["score"] == pytest.approx(1 / 6)
    assert meteor["plain decoding"]["package"] == pytest.approx(1 / 6 + 0.001)       # the package's own value is shown
    fl = {r["label"]: r for r in tables["spider_fl"]}
    sp = {r["label"]: r for r in tables["spider"]}
    assert fl["length control, eos -2"]["score"] == pytest.approx(0.1 * sp["length control, eos -2"]["score"])
    assert "vs_length" in fl["clotho LM, prior lm, a=0.3 b=0.6"]
    text = aac_check.table(record)
    assert "SPIDEr-FL" in text and "package" in text
    assert "FENSE: the project's FENSE is not scored here" in text


def test_settings_not_scored_yet_are_named(run, stand_in):
    metrics_for(run)
    aac_scores.main([str(results(run))])
    (results(run) / "length" / "aac_test_eos-2.json").unlink()
    result = aac_check.analyse(str(results(run)), resamples=200)["sets"]["test"]
    assert result["missing"] == ["length control, eos -2"]
    assert "not scored by aac-metrics yet: length control, eos -2" in aac_check.table(
        aac_check.analyse(str(results(run)), resamples=200))


def test_without_scores_it_says_what_to_run(run):
    metrics_for(run)
    with pytest.raises(SystemExit, match="submit.sh clotho-aac"):
        aac_check.analyse(str(results(run)), resamples=200)


def test_main_writes_the_tables(run, stand_in, capsys):
    metrics_for(run)
    aac_scores.main([str(results(run))])
    capsys.readouterr()
    aac_check.main([str(results(run)), "--resamples", "200"])
    assert capsys.readouterr().out == (results(run) / "aac.txt").read_text()
    assert json.loads((results(run) / "aac.json").read_text())["sets"]["test"]["n_clips"] == 6


# ---------- confirm with the new metrics ----------

def test_confirm_gets_a_table_for_each_new_metric(tmp_path, stand_in):
    from style_prior.tests import test_confirm as tc
    out = tmp_path / "c_run_s42" / "style_prior_clotho_first10"
    out.mkdir(parents=True)
    (out / "inputs.txt").write_text("FEAT_DIR=/f\nDATASET=clotho\nSET_evaluation=/clotho/test.csv:test\nDECODING=x\n")
    for (folder, stem), make in tc.SETTINGS.items():
        tc.put(out / folder, "evaluation", stem, tc.captions(make))
    tuned = tc.tuned_file(tmp_path / "tuned.json")
    before = confirm.analyse(str(out), tuned, resamples=300)
    assert list(before["metrics"]) == ["cider"]
    aac_scores.main([str(out)])
    after = confirm.analyse(str(out), tuned, resamples=300)
    assert list(after["metrics"]) == ["cider", "spice", "meteor", "spider", "spider_fl"]
    assert after["metrics"]["cider"] == before["metrics"]["cider"]           # the CIDEr part is as it was
    assert after["rule"] == before["rule"]
    against = after["metrics"]["spice"]["tuned_against"]
    assert [a["against"] for a in against] == ["the tuned length control", "the pick without a prior",
                                               "the pick without a length push", "the setting fixed before tuning"]
    text = confirm.table(after)
    for title in ("SPICE of the tuned fusion, minus", "METEOR of the tuned fusion, minus",
                  "SPIDEr of the tuned fusion, minus", "SPIDEr-FL of the tuned fusion, minus"):
        assert title in text
    assert "SPIDEr-FL: not scored" not in text and "not scored" in confirm.table(before)


# ---------- the CPU job ----------

@pytest.mark.skipif(shutil.which("java") is None, reason="CIDEr per clip needs Java")
def test_the_cpu_job_scores_checks_and_confirms(tmp_path):
    from style_prior.tests import test_confirm as tc
    out = tmp_path / "c_run_s42" / "style_prior_clotho_first10_a100"
    out.mkdir(parents=True)
    (out / "inputs.txt").write_text("FEAT_DIR=/f\nDATASET=clotho\nSET_evaluation=/clotho/test.csv:test\nDECODING=x\n")
    for (folder, stem), make in tc.SETTINGS.items():
        tc.put(out / folder, "evaluation", stem, tc.captions(make))
    tuned = tc.tuned_file(tmp_path / "tuned.json")
    stand = tmp_path / "stand_in"
    write_stand_in(stand)
    env = dict(os.environ, DECODE_OUT=str(out), TUNED=tuned, SKIP_CONDA="1",
               PYTHONPATH=os.pathsep.join([str(stand), str(REPO), os.environ.get("PYTHONPATH", "")]),
               STAND_IN_LOG=str(tmp_path / "calls.jsonl"), AAC_ARGS="--device cpu")
    result = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_aac.sbatch")], env=env, cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.rstrip().splitlines()[-1].startswith("=== all done")
    lines = result.stdout.splitlines()
    order = [l for l in lines if l.startswith(("environment:", "=== "))][:4]
    assert [l.split("  ")[0] for l in order] == ["=== aac-metrics scores", "environment: aacm",
                                                 "=== against the project's own, and the tables", "environment: audio"]
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == len(tc.SETTINGS) and all(c["n"] == 40 for c in calls)
    text = (out / "aac.txt").read_text()
    assert "the project's CIDEr is aac-metrics' CIDEr-D" in text            # the stand-in's CIDEr is pycocoevalcap's
    assert "SPIDEr-FL of the tuned fusion, minus" in (out / "confirm.txt").read_text()
    # A second run scores nothing again.
    again = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_aac.sbatch")], env=env, cwd=REPO,
                           capture_output=True, text=True)
    assert again.returncode == 0 and again.stdout.count("skip ") == len(tc.SETTINGS)
    # Without picks, no confirm.txt is made again.
    (out / "confirm.txt").unlink()
    alone = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_aac.sbatch")],
                           env={k: v for k, v in env.items() if k != "TUNED"}, cwd=REPO, capture_output=True, text=True)
    assert alone.returncode == 0 and not (out / "confirm.txt").exists()


def test_each_clip_keeps_its_own_scores(tmp_path, stand_in):
    """Clips with different captions: every stored value belongs to its clip, through both scripts."""
    out = tmp_path / "c_run" / "style_prior"
    (out / "base").mkdir(parents=True)
    (out / "inputs.txt").write_text("SET_test=data/test.csv:test\n")
    words = ["dog", "dog barks", "a dog barks", "a dog barks loudly", "a dog barks loudly now"]
    preds = {f"c{i}": {"prediction": w, "references": ["a dog barks.", "dog barks loudly."]} for i, w in enumerate(words)}
    preds = dict(reversed(list(preds.items())))                     # not in name order
    (out / "base" / "preds_test.json").write_text(json.dumps(preds))
    aac_scores.main([str(out)])
    record = json.loads((out / "base" / "aac_test.json").read_text())
    for clip, v in preds.items():
        n = len(v["prediction"].split())
        assert record["clips"][clip]["meteor"] == pytest.approx(n / (n + 5))
    arrays, _ = aac_check.stored(out / "base", "test", "", preds)
    assert arrays["meteor"].tolist() == pytest.approx([len(v["prediction"].split()) / (len(v["prediction"].split()) + 5)
                                                       for v in preds.values()])


def test_a_cider_that_differs_is_called_out(run, stand_in, monkeypatch):
    metrics_for(run)
    plain = stand_in.evaluate

    def off(candidates, mult_references, **kwargs):
        corpus, sents = plain(candidates, mult_references, **kwargs)
        sents["cider_d"] = sents["cider_d"] + 0.01
        return corpus, sents
    monkeypatch.setattr(stand_in, "evaluate", off)
    aac_scores.main([str(results(run))])
    record = aac_check.analyse(str(results(run)), resamples=200)
    verdict = record["sets"]["test"]["verdict"]
    assert not verdict["cider_same"] and verdict["cider_max"] == pytest.approx(0.01)
    assert "THEY DIFFER; look at the tokenization" in aac_check.table(record)


def test_a_java_that_names_itself_internal_passes_the_version_check(stand_in, monkeypatch):
    from aac_metrics.utils import checks
    from packaging.version import InvalidVersion
    with pytest.raises(InvalidVersion):
        checks.check_java_path("java")                              # what aac-metrics 0.5.5 did on PACE
    assert aac_scores.tolerate_java_build_names() and aac_scores.tolerate_java_build_names()
    assert checks._get_java_version("java") == "11.0.33.1" and checks.check_java_path("java")
    for version, ok in (("1.8.0", True), ("13.0.2", True), ("17.0.9", False), ("21-internal", False)):
        monkeypatch.setenv("STAND_IN_JAVA", version)
        assert checks.check_java_path("java") is ok                 # still held to 8 to 13


def test_without_the_check_module_nothing_is_wrapped(monkeypatch):
    monkeypatch.setitem(sys.modules, "aac_metrics", None)
    assert aac_scores.tolerate_java_build_names() is False

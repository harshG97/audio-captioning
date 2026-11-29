"""A run's inputs come from its own settings.txt, never from the shell."""
import pytest

from style_prior import run_settings


def make_run(tmp_path, settings, name="run"):
    run = tmp_path / name
    run.mkdir()
    for f in ("model.safetensors", "config.json"):
        (run / f).write_text("")
    (run / "settings.txt").write_text(settings)
    return str(run)


def folders(tmp_path, *names):
    made = []
    for name in names:
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
        made.append(str(tmp_path / name))
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "train.csv").write_text("youtube_id,start_time,caption\n")
    return made


def test_settings_file_with_several_pairs_to_a_line(tmp_path):
    run = make_run(tmp_path, "K=0 CACHE_K=4\nCACHE_VARIANT=\nSEED=1\nSEED=42\nnot a pair\n")
    assert run_settings.read_settings(run) == {"K": "0", "CACHE_K": "4", "CACHE_VARIANT": "", "SEED": "42"}


def test_no_retrieval_run(tmp_path, clean_env):
    feat, = folders(tmp_path, "features_beats")
    run = make_run(tmp_path, f"K=0 CACHE_K=4\nCACHE_VARIANT=\nDATA_DIR={tmp_path}/data\nFEAT_DIR={feat}\nCACHE_DIR={feat}\n")
    inputs = run_settings.resolve(run)
    assert inputs.features("val") == f"{feat}/audiocaps_val.hdf5"
    assert inputs.cache("test") == f"{feat}/empty_test.json"
    assert inputs.labels_file("val") is None and inputs.labels_dir is None
    assert inputs.train_csv == f"{tmp_path}/data/train.csv"
    assert inputs.needed("val") == [f"{feat}/audiocaps_val.hdf5", f"{feat}/empty_val.json"]
    assert inputs.notes == []


def test_retrieval_and_labels_run(tmp_path, clean_env):
    feat, cache, labels = folders(tmp_path, "features_beats", "features_paper", "labels")
    base = f"K=3 CACHE_K=4\nCACHE_VARIANT=_dedup\nDATA_DIR={tmp_path}/data\nFEAT_DIR={feat}\nCACHE_DIR={cache}\nLABELS=5\n"
    inputs = run_settings.resolve(make_run(tmp_path, base + f"LABELS_DIR={labels}\n", "with"))
    assert inputs.cache("val") == f"{cache}/retrieved_top4_dedup_val.json"
    assert inputs.labels_file("val") == f"{labels}/labels_val.json"
    assert inputs.needed("val")[-1] == f"{labels}/labels_val.json"
    # No LABELS_DIR recorded: the labels sit with the features, as in the training job.
    assert run_settings.resolve(make_run(tmp_path, base, "without")).labels_file("test") == f"{feat}/labels_test.json"


def test_folders_left_in_the_environment_are_ignored(tmp_path, monkeypatch):
    """The bug of the first decode job: FEAT_DIR exported in ~/.bashrc."""
    feat, other = folders(tmp_path, "features_beats", "features")
    run = make_run(tmp_path, f"K=2 CACHE_K=4\nDATA_DIR={tmp_path}/data\nFEAT_DIR={feat}\nCACHE_DIR={feat}\nLABELS=3\n")
    for name in ("FEAT_DIR", "CACHE_DIR", "LABELS_DIR"):
        monkeypatch.setenv(name, other)
    inputs = run_settings.resolve(run)
    assert (inputs.feat_dir, inputs.cache_dir, inputs.labels_dir) == (feat, feat, feat)


def test_folders_given_on_purpose_are_used(tmp_path, clean_env):
    feat, other = folders(tmp_path, "features_beats", "elsewhere")
    run = make_run(tmp_path, f"K=0 CACHE_K=4\nDATA_DIR={tmp_path}/data\nFEAT_DIR={feat}\nCACHE_DIR={feat}\n")
    inputs = run_settings.resolve(run, feat_dir=other + "/", train_csv=f"{tmp_path}/data/train.csv")
    assert inputs.feat_dir == other and inputs.cache_dir == feat


def test_run_copied_from_another_machine_uses_the_folder_of_the_same_name(tmp_path, clean_env):
    here, = folders(tmp_path, "scratch/features_beats")
    run = make_run(tmp_path, f"K=0 CACHE_K=4\nDATA_DIR={tmp_path}/data\n"
                             "FEAT_DIR=/other/machine/features_beats\nCACHE_DIR=/other/machine/features_beats\n")
    inputs = run_settings.resolve(run, scratch=str(tmp_path / "scratch"))
    assert inputs.feat_dir == here
    assert len(inputs.notes) == 2 and "not on this machine" in inputs.notes[0]
    with pytest.raises(SystemExit, match="neither"):
        run_settings.resolve(run, scratch=str(tmp_path / "empty"))


@pytest.mark.parametrize("settings, message", [
    ("CACHE_K=4\nFEAT_DIR=x\n", "K and CACHE_K"),
    ("K=0 CACHE_K=4\nCACHE_DIR=x\n", "does not record FEAT_DIR"),
    ("K=0 CACHE_K=4\nLABELS=many\n", "LABELS"),
])
def test_unreadable_settings_stop_it(tmp_path, clean_env, settings, message):
    with pytest.raises(SystemExit, match=message):
        run_settings.resolve(make_run(tmp_path, settings))


def test_not_a_finished_run(tmp_path, clean_env):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="not a finished run"):
        run_settings.resolve(str(tmp_path / "empty"))


def test_missing_train_csv(tmp_path, clean_env):
    feat, = folders(tmp_path, "features_beats")
    run = make_run(tmp_path, f"K=0 CACHE_K=4\nDATA_DIR={tmp_path}/nowhere\nFEAT_DIR={feat}\nCACHE_DIR={feat}\n")
    with pytest.raises(SystemExit, match="train.csv"):
        run_settings.resolve(run)
    assert run_settings.train_csv_of(run, f"{tmp_path}/data/train.csv") == f"{tmp_path}/data/train.csv"


def test_main_prints_the_train_csv(tmp_path, clean_env, capsys):
    feat, = folders(tmp_path, "features_beats")
    run = make_run(tmp_path, f"K=0 CACHE_K=4\nDATA_DIR={tmp_path}/data\nFEAT_DIR={feat}\nCACHE_DIR={feat}\n")
    run_settings.main(["--run", run + "/"])
    assert capsys.readouterr().out.strip() == f"{tmp_path}/data/train.csv"

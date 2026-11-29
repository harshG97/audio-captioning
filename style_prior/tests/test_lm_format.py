"""The style LMs must be trained on exactly the tokens the captioner's decoder
sees with no retrieval: same start token, prompt, caption tokens and ending."""
import json

import pytest

from data.recap_dataset import RecapDataset
from style_prior import lm_format
from style_prior.tests.conftest import TRAIN, VAL


def recap_examples(world, tokenizer, tmp_path, start_id):
    """What RecapDataset gives the captioner for the val clips, K=0."""
    cache = tmp_path / "empty.json"
    cache.write_text(json.dumps({key: [] for key in VAL}))
    ds = RecapDataset(csv_path=str(world["data"] / "val.csv"),
                      hdf5_path=str(world["feats"] / "audiocaps_val.hdf5"),
                      retrieval_cache_path=str(cache), tokenizer=tokenizer, dataset="audiocaps",
                      max_length=128, decoder_start_token_id=start_id)
    return [(ds.df.iloc[i]["caption"], ds[i]) for i in range(len(ds))]


def test_lm_examples_equal_the_captioners_training_targets(world, tokenizer, tmp_path):
    start_id = lm_format.run_start_id(str(world["run"]), tokenizer)
    examples = recap_examples(world, tokenizer, tmp_path, None)
    assert len(examples) == sum(len(refs) for refs in VAL.values())
    for caption, item in examples:
        input_ids, labels = lm_format.lm_example(tokenizer, caption, start_id)
        assert input_ids == item["decoder_input_ids"].tolist()
        assert labels == item["labels"].tolist()


def test_the_caption_ends_with_the_captioners_own_end_token(world, tokenizer):
    """The project ends captions with ".", not with GPT-2's <|endoftext|>: a
    style LM trained with the base model's tokenizer would never learn to
    end a caption the way the captioner does."""
    assert tokenizer.eos_token == "."
    base = lm_format.load_tokenizer(world["gpt2"])
    assert base.eos_token_id != tokenizer.eos_token_id
    ids = lm_format.caption_ids(tokenizer, "a dog barks.")
    assert ids[-1] == tokenizer.eos_token_id and ids[-2] == tokenizer.eos_token_id   # "." of the text, then eos
    _, labels = lm_format.lm_example(tokenizer, "a dog barks.", 0)
    assert labels[-1] == tokenizer.eos_token_id


def test_prefix_is_start_token_and_base_prompt(tokenizer):
    prefix = lm_format.lm_prefix_ids(tokenizer, 7)
    assert prefix[0] == 7
    assert tokenizer.decode(prefix[1:]) == "This audio sounds like"
    input_ids, labels = lm_format.lm_example(tokenizer, "a dog barks.", 7)
    assert input_ids[: len(prefix)] == prefix
    assert labels[: len(prefix) - 1] == [-100] * (len(prefix) - 1)      # the loss starts at the caption
    assert labels[len(prefix) - 1] != -100


def test_a_long_caption_is_kept_and_the_prompt_trimmed(tokenizer):
    caption = " ".join(["a dog barks"] * 12) + "."
    full_in, full_lab = lm_format.lm_example(tokenizer, caption, 7, max_length=128)
    n_caption = sum(x != -100 for x in full_lab)
    short_in, short_lab = lm_format.lm_example(tokenizer, caption, 7, max_length=n_caption + 2)
    assert len(short_in) == len(short_lab) == n_caption + 1
    assert [x for x in short_lab if x != -100] == [x for x in full_lab if x != -100]
    cut_in, cut_lab = lm_format.lm_example(tokenizer, caption, 7, max_length=10)
    assert len(cut_in) == len(cut_lab) == 9 and -100 not in cut_lab
    assert cut_lab[-1] == tokenizer.eos_token_id


@pytest.mark.parametrize("change, word", [
    ({"eos_token_id": 3}, "end-of-caption token"),
    ({"start_token_id": 3}, "start token"),
    ({"base_prompt": "Caption:"}, "prompt"),
    ({"vocab_fingerprint": "0" * 16}, "vocabulary"),
])
def test_an_lm_in_another_layout_is_refused(tokenizer, change, word):
    info = lm_format.layout(tokenizer, 7)
    lm_format.check_compatible("lm", info, tokenizer, 7)          # its own layout passes
    with pytest.raises(SystemExit, match=word):
        lm_format.check_compatible("lm", {**info, **change}, tokenizer, 7)


def test_vocab_fingerprint_tells_vocabularies_apart(world, tokenizer):
    base = lm_format.load_tokenizer(world["gpt2"])
    assert lm_format.vocab_fingerprint(base) == lm_format.vocab_fingerprint(tokenizer)   # same words
    base.add_tokens(["zzzq"])
    assert lm_format.vocab_fingerprint(base) != lm_format.vocab_fingerprint(tokenizer)


def test_training_captions_are_not_evaluation_captions():
    held = {c for refs in VAL.values() for c in refs}
    assert set(TRAIN) - held        # the fixture has training captions of its own

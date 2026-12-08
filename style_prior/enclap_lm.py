"""Style language models in EnCLAP's layout, and the caption sets they learn.

    python -m style_prior.enclap_lm captions --enclap_dir <their repo> --out_dir <lms>/captions \
        --exclude_csv <their csv/clotho/valid.csv> <their csv/clotho/test.csv> <our Clotho val.csv> <test.csv>
    python -m style_prior.enclap_lm train --captions <lms>/captions/clotho.json --output_dir <lms>/clotho

EnCLAP's decoder is BART's, with BART's tokenizer, so the GPT-2 style LMs of
lm_format.py cannot be fused with it (check_compatible refuses, both ways).
These LMs learn captions exactly as EnCLAP's decoder was trained to write
them (their data/preprocess.py): the target is tokenizer(caption), that is
[bos 0, caption tokens, eos 2], with the caption as written (no leading
space, casing and punctuation kept), and the decoder input is that shifted
right after the start token 2. So the decoder sees [2, 0] before the first
caption word, and an LM example is

    input_ids  [2, 0, c1, ..., cn]
    labels     [-, c1, c2, ..., eos]

with the loss on the caption tokens and the eos; the bos after the start
token is forced in decoding and is not learned. At decoding time the LM sees
PREFIX ([2, 0]) and then what EnCLAP generated after it: LMScorer(lm, PREFIX,
suffix_start=2).

The model is BART-base's decoder trained as a causal LM (BartForCausalLM),
with the tokenizer EnCLAP decodes with (facebook/bart-large: the same
vocabulary as bart-base, which their training used; the vocabulary
fingerprint is recorded and checked against EnCLAP's at decoding time).

captions: the training captions of each EnCLAP checkpoint, from their own
CSVs (csv/<dataset>/train.csv), unchanged. A Clotho development clip whose
name is also in a scored set (--exclude_csv) is left out, as
clotho_captions.py does for our own Clotho LM; more than MAX_SHARED such
clips means the files are not separate splits, and it stops.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

LAYOUT = "enclap"
PREFIX = (2, 0)                 # decoder start, forced bos: what EnCLAP's decoder sees before the caption
BOS, EOS = 0, 2
TOKENIZER = "facebook/bart-large"
BASE_MODEL = "facebook/bart-base"
DATASETS = ("audiocaps", "clotho")
MAX_SHARED = 20
INFO_FILE = "style_lm.json"


# ---------- the layout ----------

def caption_ids(tokenizer, caption: str) -> list[int]:
    """The caption's tokens as EnCLAP's decoder writes them after PREFIX, eos last."""
    ids = list(tokenizer(caption)["input_ids"])
    if len(ids) < 3 or ids[0] != BOS or ids[-1] != EOS:
        raise ValueError(f"the tokenizer does not frame {caption!r} as [bos, ..., eos] (got {ids[:3]}...)")
    return ids[1:]


def lm_example(tokenizer, caption: str, max_length: int = 128) -> tuple[list[int], list[int]]:
    """(input_ids, labels), already shifted: input_ids[i] is the context for labels[i]."""
    cap = caption_ids(tokenizer, caption)
    if len(cap) + 1 > max_length:
        cap = cap[: max_length - 2] + [EOS]
    return list(PREFIX) + cap[:-1], [-100] + cap


def layout(tokenizer) -> dict:
    """Everything that must agree between a style LM and EnCLAP's decoder."""
    from style_prior.lm_format import vocab_fingerprint
    return {"layout": LAYOUT, "prefix_ids": list(PREFIX), "eos_token_id": EOS,
            "vocab_fingerprint": vocab_fingerprint(tokenizer)}


def check_compatible(lm_dir: str, info: dict, tokenizer) -> None:
    """Stop unless the style LM was trained in EnCLAP's layout, with this vocabulary."""
    want = layout(tokenizer)
    problems = [f"{key}: the LM has {info.get(key)!r}, EnCLAP {value!r}" for key, value in want.items()
                if info.get(key) != value]
    if problems:
        raise SystemExit(f"the style LM {lm_dir} cannot be fused with EnCLAP (" + "; ".join(problems)
                         + "). Train it with style_prior.enclap_lm.")


def read_info(lm_dir: str) -> dict:
    path = Path(lm_dir, INFO_FILE)
    if not path.is_file():
        raise SystemExit(f"{lm_dir} has no {INFO_FILE}: not a style LM")
    return json.loads(path.read_text())


# ---------- the caption sets ----------

def names_of(csv) -> set[str]:
    """Clip names (file names without extension) of a CSV of theirs (file_path) or ours (file_name)."""
    df = pd.read_csv(csv)
    column = "file_path" if "file_path" in df.columns else "file_name" if "file_name" in df.columns else None
    if column is None:
        raise SystemExit(f"{csv} has neither file_path nor file_name")
    return {Path(str(p)).stem for p in df[column]}


def training_captions(csv, exclude: Optional[set[str]] = None) -> tuple[list[str], dict]:
    """Their training captions, unchanged, without the clips named in `exclude`."""
    df = pd.read_csv(csv, keep_default_na=False)
    if not {"file_path", "caption"} <= set(df.columns):
        raise SystemExit(f"{csv} has no file_path and caption columns: not one of EnCLAP's training CSVs")
    names = df["file_path"].astype(str).map(lambda p: Path(p).stem)
    shared = sorted(set(names) & (exclude or set()))
    if len(shared) > MAX_SHARED:
        raise SystemExit(f"{len(shared)} clips of {csv} are also in a scored set (e.g. {shared[:3]}): these are "
                         "not separate splits")
    keep = ~names.isin(shared) & (df["caption"].astype(str).str.strip() != "")
    captions = df.loc[keep, "caption"].astype(str).tolist()
    return captions, {"csv": str(csv), "rows": len(df), "captions": len(captions),
                      "left_out_clips": shared, "left_out_captions": int((names.isin(shared)).sum()),
                      "empty": int((df["caption"].astype(str).str.strip() == "").sum())}


def make_captions(enclap_dir, out_dir, exclude_csvs: Sequence[str]) -> dict:
    exclude = set().union(*(names_of(c) for c in exclude_csvs)) if exclude_csvs else set()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"enclap_dir": str(enclap_dir), "exclude_csv": [str(c) for c in exclude_csvs]}
    for dataset in DATASETS:
        captions, record = training_captions(Path(enclap_dir, "csv", dataset, "train.csv"),
                                             exclude if dataset == "clotho" else None)
        (out / f"{dataset}.json").write_text(json.dumps(captions, ensure_ascii=False) + "\n")
        report[dataset] = record
        print(f"{dataset}: {record['captions']} captions ({len(record['left_out_clips'])} clips also in a scored set "
              f"left out)")
    (out / "captions.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


# ---------- training ----------

def load_base(base_model: str):
    """BART-base's decoder as a causal LM, with every weight from the checkpoint.

    facebook/bart-base is saved as a whole BartModel: its token embeddings are `shared.weight`, which
    BartForCausalLM does not look for (it wants decoder.embed_tokens.weight), so from_pretrained leaves
    them, and the output layer tied to them, at random values with only a warning. They are copied from
    the checkpoint here. Any other weight the loading missed stops the training.
    """
    import torch
    from transformers import AutoModel, AutoModelForCausalLM
    model, loading = AutoModelForCausalLM.from_pretrained(base_model, output_loading_info=True)
    missing = [k for k in loading.get("missing_keys", []) if not k.startswith("lm_head")]
    if any(k.endswith("decoder.embed_tokens.weight") for k in missing):
        shared = AutoModel.from_pretrained(base_model).get_input_embeddings().weight
        embeddings = model.get_input_embeddings()
        if shared.shape != embeddings.weight.shape:
            raise SystemExit(f"{base_model}: its shared embeddings are {tuple(shared.shape)}, the decoder's "
                             f"{tuple(embeddings.weight.shape)}")
        with torch.no_grad():
            embeddings.weight.copy_(shared)
        model.tie_weights()
        missing = [k for k in missing if not k.endswith("decoder.embed_tokens.weight")]
        print(f"{base_model}: the decoder's token embeddings copied from its shared embeddings")
    if missing:
        raise SystemExit(f"{base_model}: {len(missing)} decoder weights were not found in the checkpoint "
                         f"(e.g. {missing[:3]}), so they would start untrained")
    output = model.get_output_embeddings()
    if output is not None and not torch.equal(output.weight, model.get_input_embeddings().weight):
        raise SystemExit(f"{base_model}: the output layer is not the token embeddings, as BART's is")
    return model

def train(captions_path: str, output_dir: str, tokenizer_name: str = TOKENIZER, base_model: str = BASE_MODEL,
          epochs: int = 3, batch_size: int = 32, lr: float = 5e-5, warmup: float = 0.06, heldout: float = 0.05,
          max_length: int = 128, seed: int = 0, device=None, tokenizer=None) -> dict:
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    from style_prior.lm_format import describe, load_captions, set_name
    from style_prior.lm_utils import batches, loss_sum, pad_batch, perplexity, token_nll
    from style_prior.train_style_lm import split_heldout

    if epochs < 1:
        raise SystemExit("--epochs must be 1 or more")
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    captions = load_captions(captions_path)
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(tokenizer_name)
    model = load_base(base_model).to(device)
    if model.config.vocab_size != len(tokenizer):
        raise SystemExit(f"{base_model} has {model.config.vocab_size} tokens and {tokenizer_name} has "
                         f"{len(tokenizer)}: they do not share a vocabulary")
    train_idx, held_idx = split_heldout(len(captions), heldout, seed)
    examples = [lm_example(tokenizer, c, max_length) for c in captions]
    train_set = [examples[i] for i in train_idx]
    held = [examples[i] for i in held_idx]
    pad_id = tokenizer.pad_token_id
    print(f"{set_name(captions_path)}: {len(train_set)} captions to train on, {len(held)} held out, device {device}")

    steps = epochs * -(-len(train_set) // batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup * steps), steps)
    order_rng = random.Random(seed)
    start_nll = token_nll(model, held, pad_id, device)
    print(f"before training: held-out loss {start_nll:.4f} (perplexity {perplexity(start_nll):.1f})")
    best_nll, best_epoch, best_state = float("inf"), 0, None
    began = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = list(train_set)
        order_rng.shuffle(shuffled)
        total, count = 0.0, 0
        for batch in batches(shuffled, batch_size):
            loss, n = loss_sum(model, *pad_batch(batch, pad_id, device))
            (loss / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.item()
            count += n
        held_nll = token_nll(model, held, pad_id, device)
        print(f"epoch {epoch}: train loss {total / count:.4f}  held-out loss {held_nll:.4f} "
              f"(perplexity {perplexity(held_nll):.1f})")
        if held_nll < best_nll:
            best_nll, best_epoch = held_nll, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    if best_state is None:
        raise SystemExit("the held-out loss was never a number: nothing is saved")
    model.load_state_dict(best_state)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    info = {"set": set_name(captions_path), "captions": captions_path, **describe(captions),
            "n_train": len(train_set), "n_heldout": len(held), "heldout_fraction": heldout,
            "base_model": base_model, "tokenizer": tokenizer_name, **layout(tokenizer), "max_length": max_length,
            "epochs": epochs, "best_epoch": best_epoch, "lr": lr, "batch_size": batch_size, "seed": seed,
            "heldout_loss_before": round(start_nll, 5), "heldout_loss": round(best_nll, 5),
            "heldout_perplexity": round(perplexity(best_nll), 3)}
    (out / INFO_FILE).write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")     # last: marks it done
    print(f"saved the epoch-{best_epoch} weights to {out}  ({time.time() - began:.0f} s of training)")
    return info


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Style LMs in EnCLAP's layout.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("captions", help="their training captions, one JSON list per dataset")
    c.add_argument("--enclap_dir", required=True)
    c.add_argument("--out_dir", required=True)
    c.add_argument("--exclude_csv", nargs="*", default=[], help="CSVs of the scored Clotho sets")
    t = sub.add_parser("train", help="BART-base's decoder as a causal LM on one caption list")
    t.add_argument("--captions", required=True)
    t.add_argument("--output_dir", required=True)
    t.add_argument("--tokenizer", default=TOKENIZER)
    t.add_argument("--base_model", default=BASE_MODEL)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch_size", type=int, default=32)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--heldout", type=float, default=0.05)
    t.add_argument("--max_length", type=int, default=128)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if args.command == "captions":
        make_captions(args.enclap_dir, args.out_dir, args.exclude_csv)
    else:
        train(args.captions, args.output_dir, args.tokenizer, args.base_model, args.epochs, args.batch_size,
              args.lr, heldout=args.heldout, max_length=args.max_length, seed=args.seed, device=args.device)


if __name__ == "__main__":
    main()

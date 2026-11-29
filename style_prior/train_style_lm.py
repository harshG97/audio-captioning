"""Fine-tune a small causal language model on one caption set.

    python -m style_prior.train_style_lm --captions <sets>/short.json \
        --captioner ~/scratch/recap/runs/<a finished run> \
        --output_dir ~/scratch/recap/style_prior/lms/short

The model learns captions in the layout the captioner's decoder uses with no
retrieval (see lm_format.py), so its next-word probabilities line up with the
captioner's, position for position. The tokenizer, with the project's own
end-of-caption token, is taken from the finished run given as --captioner;
nothing else of that run is used. Text only: no audio is involved.

A part of the set (--heldout) is kept out of training; the weights with the
lowest loss on it are the ones saved.
"""
from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, get_linear_schedule_with_warmup

from model.device import best_device
from style_prior.lm_format import (describe, layout, load_captions, load_tokenizer, run_start_id, set_name,
                                   write_info)
from style_prior.lm_utils import batches, encode, loss_sum, pad_batch, perplexity, token_nll


def split_heldout(n: int, fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """(train indices, held-out indices); at least one caption is held out."""
    if not 0.0 < fraction < 0.5:
        raise SystemExit("--heldout must be above 0 and below 0.5")
    if n < 4:
        raise SystemExit(f"{n} captions are too few to train on and hold some out")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    k = max(1, round(n * fraction))
    return sorted(order[k:]), sorted(order[:k])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune a causal LM on a caption set.")
    p.add_argument("--captions", required=True, help="A JSON list written by style_prior.build_style_sets")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--captioner", required=True,
                   help="A finished run; its tokenizer and start token define the layout the LM is trained in.")
    p.add_argument("--base_model", default="gpt2",
                   help="Pretrained LM to start from; it must share the captioner's vocabulary "
                        "(any GPT-2 size does for a GPT-2 captioner).")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=float, default=0.06, help="Share of the steps spent warming up.")
    p.add_argument("--heldout", type=float, default=0.05)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if args.epochs < 1:
        raise SystemExit("--epochs must be 1 or more")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device else best_device()
    captions = load_captions(args.captions)
    for f in ("config.json", "tokenizer_config.json"):
        if not Path(args.captioner, f).is_file():
            raise SystemExit(f"{args.captioner} has no {f}: not a finished run")
    tokenizer = load_tokenizer(args.captioner)
    start_id = run_start_id(args.captioner, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.base_model).to(device)
    if model.config.vocab_size != len(tokenizer):
        raise SystemExit(f"{args.base_model} has {model.config.vocab_size} tokens and the tokenizer of "
                         f"{args.captioner} has {len(tokenizer)}: they do not share a vocabulary")

    train_idx, held_idx = split_heldout(len(captions), args.heldout, args.seed)
    examples = encode(tokenizer, captions, start_id, args.max_length)
    train = [examples[i] for i in train_idx]
    held = [examples[i] for i in held_idx]
    pad_id = tokenizer.pad_token_id
    print(f"{set_name(args.captions)}: {len(train)} captions to train on, {len(held)} held out, device {device}")

    steps = args.epochs * -(-len(train) // args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * steps), steps)
    order_rng = random.Random(args.seed)

    start_nll = token_nll(model, held, pad_id, device)
    print(f"before training: held-out loss {start_nll:.4f} (perplexity {perplexity(start_nll):.1f})")
    best_nll, best_epoch, best_state = float("inf"), 0, None
    began = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = list(train)
        order_rng.shuffle(shuffled)
        total, count = 0.0, 0
        for batch in batches(shuffled, args.batch_size):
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

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    write_info(str(out), {
        "set": set_name(args.captions), "captions": args.captions, **describe(captions),
        "n_train": len(train), "n_heldout": len(held), "heldout_fraction": args.heldout,
        "base_model": args.base_model, "captioner": args.captioner, **layout(tokenizer, start_id),
        "max_length": args.max_length,
        "epochs": args.epochs, "best_epoch": best_epoch, "lr": args.lr, "batch_size": args.batch_size,
        "seed": args.seed, "heldout_loss_before": round(start_nll, 5),
        "heldout_loss": round(best_nll, 5), "heldout_perplexity": round(perplexity(best_nll), 3),
    })
    print(f"saved the epoch-{best_epoch} weights to {out}  ({time.time() - began:.0f} s of training)")


if __name__ == "__main__":
    main()

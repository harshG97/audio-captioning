"""EnCLAP (base or large), loaded and decoded in the `audio` environment.

Their model class (modeling/enclap_bart.py of their repository, kept outside
this repo) imports `_expand_mask` from transformers' BART module, which
transformers 4.45 renamed `_prepare_4d_attention_mask` (same arguments, same
result). The shim below puts the old name back before their module is
imported, and only when it is missing; nothing else is patched. The model is
loaded with eager attention, as transformers 4.29 ran it.

Decoding is theirs (inference.py, `_infer`): one clip at a time, input built as

    [bos, bos, EnCodec frames (at most max_position_embeddings - 3), eos]

with the CLAP embedding in place of position 0, and their generation settings
(GENERATION; a test reads them out of their inference.py). The caption is
their `batch_decode(..., skip_special_tokens=True)` of the best beam. Every
generated sequence starts with DECODER_PREFIX ([2, 0]: decoder start, forced
bos) and is checked to; the caption is everything after it.

A logits processor (style_prior.fusion) can be added; it runs after the ones
their settings make (forced bos and eos, no repeated 3-grams), as
transformers appends a caller's processors. Beam search must then return a
real beam, never a filler (see style_prior.fusion), and this is checked.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

GENERATION = {"bos_token_id": 0, "decoder_start_token_id": 2, "early_stopping": True, "eos_token_id": 2,
              "forced_bos_token_id": 0, "forced_eos_token_id": 2, "no_repeat_ngram_size": 3, "num_beams": 4,
              "pad_token_id": 1, "max_length": 50}
DECODER_PREFIX = (2, 0)
BOS, EOS = 0, 2
TOKENIZER = "facebook/bart-large"       # what their inference.py loads (bart-base's vocabulary, which training used)
WEIGHTS = "pytorch_model.bin"
REAL_SCORE_FLOOR = -1e20                # as style_prior.fusion: below it, a beam is a filler


def apply_shim() -> bool:
    """Give transformers' BART module back the `_expand_mask` their model imports. True if it was missing."""
    from transformers.models.bart import modeling_bart
    if hasattr(modeling_bart, "_expand_mask"):
        return False
    from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask

    def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None) -> torch.Tensor:
        return _prepare_4d_attention_mask(mask, dtype, tgt_len)
    modeling_bart._expand_mask = _expand_mask
    return True


def their_module(enclap_dir):
    """Their modeling/enclap_bart.py, imported from their repository. Their folder is on the import path only
    while it is imported: it also has a `data` package, which must not stand in for this repo's."""
    enclap_dir = str(Path(enclap_dir).resolve())
    if not Path(enclap_dir, "modeling", "enclap_bart.py").is_file():
        raise SystemExit(f"{enclap_dir} is not EnCLAP's repository (no modeling/enclap_bart.py)")
    loaded = sys.modules.get("modeling.enclap_bart")
    if loaded is not None:
        if not str(Path(loaded.__file__).resolve()).startswith(enclap_dir + "/"):
            raise SystemExit(f"another modeling.enclap_bart is imported already ({loaded.__file__})")
        return loaded
    apply_shim()
    sys.path.insert(0, enclap_dir)
    try:
        import modeling.enclap_bart as module
    finally:
        sys.path.remove(enclap_dir)
    return module


def their_generation(enclap_dir) -> dict:
    """The generation settings their inference.py sets (self.generation_config), read without importing it."""
    tree = ast.parse(Path(enclap_dir, "inference.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "generation_config"
                                                for t in node.targets):
            found = ast.literal_eval(node.value)
            found.pop("_from_model_config", None)
            return found
    raise SystemExit(f"{enclap_dir}/inference.py sets no generation_config")


def commit_of(repo) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def inputs(codes: np.ndarray, clap: np.ndarray, max_positions: int, device=None) -> dict:
    """Their `_infer` input for one clip: bos, bos, the frames (cut at max_positions - 3), eos; the mask marks
    the frames; the CLAP embedding goes in as given (the model puts it at position 0)."""
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.shape[0] == 0:
        raise ValueError(f"EnCodec codes are frames x codebooks (got {codes.shape})")
    frames = torch.from_numpy(codes[: max_positions - 3].astype(np.int64)).unsqueeze(0)
    n, k = frames.shape[1], frames.shape[2]
    input_ids = torch.cat([torch.full((1, 2, k), BOS, dtype=torch.long), frames,
                           torch.full((1, 1, k), EOS, dtype=torch.long)], dim=1)
    encodec_mask = torch.tensor([[0, 0] + [1] * n + [0]], dtype=torch.long)
    clap_embedding = torch.from_numpy(np.asarray(clap, dtype=np.float32)).unsqueeze(0)
    found = {"input_ids": input_ids, "encodec_mask": encodec_mask, "clap_embedding": clap_embedding}
    return {k: v.to(device) for k, v in found.items()} if device is not None else found


class EnClap:
    """One EnCLAP checkpoint, ready to decode clips one at a time as their inference.py does."""

    def __init__(self, checkpoint_dir, enclap_dir, device="cpu", tokenizer=None):
        self.checkpoint_dir, self.enclap_dir = str(checkpoint_dir), str(enclap_dir)
        found = their_generation(enclap_dir)
        if found != GENERATION:
            raise SystemExit(f"{enclap_dir}/inference.py decodes with {found}, not {GENERATION}")
        module = their_module(enclap_dir)
        self.device = torch.device(device)
        self.model = module.EnClapBartForConditionalGeneration.from_pretrained(
            self.checkpoint_dir, attn_implementation="eager").to(self.device).eval()
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
        self.tokenizer = tokenizer
        self.max_positions = int(self.model.config.max_position_embeddings)
        self.commit = commit_of(enclap_dir)

    @torch.no_grad()
    def generate(self, codes: np.ndarray, clap: np.ndarray, processor=None) -> tuple[str, str, list[int]]:
        """(caption, stop reason, token ids after the prefix) for one clip. Stop reason: "eos" when the model
        ended the caption, "max_length" when their length limit did."""
        from transformers import LogitsProcessorList
        kwargs = dict(inputs(codes, clap, self.max_positions, self.device), **GENERATION)
        if processor is not None:
            kwargs.update(logits_processor=LogitsProcessorList([processor]), return_dict_in_generate=True,
                          output_scores=True)
        out = self.model.generate(**kwargs)
        sequences = out.sequences if processor is not None else out
        if processor is not None:
            best = getattr(out, "sequences_scores", None)
            if best is not None and not bool((best > REAL_SCORE_FLOOR).all()):
                raise RuntimeError(f"beam search returned a filler beam (score {best.tolist()}); "
                                   "this is a bug in style_prior.fusion")
        ids = sequences[0].tolist()
        if tuple(ids[:len(DECODER_PREFIX)]) != DECODER_PREFIX:
            raise RuntimeError(f"the caption does not start with {list(DECODER_PREFIX)} (got {ids[:4]}): "
                               "not the decoding EnCLAP was trained for")
        caption = self.tokenizer.batch_decode(sequences, skip_special_tokens=True)[0]
        generated = ids[len(DECODER_PREFIX):]
        stop = "eos" if generated and generated[-1] == EOS and len(ids) < GENERATION["max_length"] else "max_length"
        return caption, stop, generated

    def record(self) -> dict:
        from style_prior.enclap_features import sha256
        return {"weights_sha256": sha256(Path(self.checkpoint_dir, WEIGHTS)), "enclap_commit": self.commit}

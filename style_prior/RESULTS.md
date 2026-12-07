# Style-prior fusion: results through stage 4

As of 2026-12-07. Every number here comes from the stage reports (`confirm.py`, `stage3_report.py`, `stage4_report.py`, `aac_check.py`); the plans and rules are in the project docs named in the README. No captions are reproduced.

## Summary

The prior-subtracted fusion beats a tuned length control in both directions between AudioCaps and Clotho, on five of five seeds each way. It also adds to retrieval from AudioCaps to Clotho, but adds little from Clotho to AudioCaps, where retrieved AudioCaps captions already do most of the work.

| Setting | Seeds | Plain | Tuned length control | Tuned fusion | Fusion minus length control | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| AudioCaps to Clotho (stage 2) | 5 | 0.194 | 0.234 | 0.282 | +0.048 (sd 0.008) | replicates |
| AudioCaps to Clotho, with retrieval (stage 3, LAION / DRCap retriever) | 2 + 2 | 0.243 / 0.234 | 0.289 / 0.284 | 0.358 / 0.351 | +0.066 to +0.069 | stacks |
| Clotho to AudioCaps (stage 4) | 5 | 0.298 | 0.315 | 0.393 | +0.078 (sd 0.015) | transfers, replicates |
| Clotho to AudioCaps, with retrieval (stage 4) | 5 | 0.499 | 0.503 | 0.527 | +0.025 (sd 0.012) | redundant |

CIDEr on the full target test set (Clotho evaluation, 1,045 clips; AudioCaps test, 975 clips), means over seeds. Every verdict comes from a rule fixed before that stage's test set was decoded. The last row's verdict is read on seeds 42 and 1; seeds 2 to 4 were added afterwards and carry no verdict.

## Setup

Every comparison holds the captioner fixed and changes only how it decodes, so the fusion is always judged against the same model's own baselines.

- **Captioners.** BEATs features (the checkpoint fine-tuned on AudioSet labels; the first 10 s of each clip) and a GPT-2 medium decoder with cross-attention, trained by the main RECAP pipeline. K0 has no retrieval. KR puts 3 retrieved captions in its prompt: KR-laion retrieves with LAION-CLAP, KR-drcap with DRCap's CLAP, which never saw AudioCaps or Clotho captions.
- **Directions.** Stages 1 to 3: trained on AudioCaps (paper split), decoded on Clotho. Stage 4: trained on Clotho development captions, decoded on AudioCaps.
- **The fusion.** At each beam-search step: score = log p(captioner) - a * log p(prior LM) + b * log p(target LM), only over tokens the captioner gives at least 10% of its top token's probability, plus an optional push on ending the caption. The prior LM is GPT-2 small on the captioner's own training captions; the target LM is GPT-2 small on the target dataset's training captions. Nothing is retrained.
- **Baselines.** Plain decoding, and the tuned length control: only an end-of-caption bias, tuned on the same validation set as the fusion.
- **Tuning.** Stages 2 to 4: on the target dataset's validation set, by CIDEr averaged over seeds 42 and 1 (stage 1 used fixed weights). If a pick sat on an edge of the grid, the grid was widened once. The picks were written before the test set was decoded with them.
- **Judging.** A rule per stage, fixed in advance. From stage 2 on: a minimum CIDEr gain over the tuned length control on each seed, with its 95% interval clear of zero (paired bootstrap over clips, 10,000 resamples), and FENSE not falling. SPICE, METEOR, SPIDEr and SPIDEr-FL come from aac-metrics; the project's CIDEr and FENSE match that package exactly.

## Stage 1: first test, AudioCaps to Clotho

With fixed weights and no tuning, a Clotho LM with the AudioCaps prior subtracted beat the length control at the same caption length on both seeds, passing the rule narrowly (bar: +0.05 over plain and +0.03 over length).

| Seed | Plain CIDEr | Fusion minus plain | Fusion minus length control, same length |
| --- | --- | --- | --- |
| 42 | 0.188 | +0.058 [+0.046, +0.070] | +0.032 [+0.022, +0.043] |
| 1 | 0.198 | +0.057 [+0.044, +0.070] | +0.034 [+0.022, +0.047] |

Setting: prior LM `all`, target LM `clotho`, a = 0.3, b = 0.3, Clotho evaluation, 1,045 clips.

- **The gain is Clotho's wording, not length.** An AudioCaps LM for long captions as the target did no better than the length control (-0.007 to +0.010).
- **Showing the whole clip did not help.** Back-to-back 10 s windows and the first 10 s scored within 0.004 on validation, so the first 10 s stayed the default.
- An earlier pilot within AudioCaps (short against long caption styles) narrowly missed its own rule; Clotho was tested next anyway.

## Stage 2: AudioCaps to Clotho, tuned, five seeds

Tuned on Clotho validation, the fusion beats the tuned length control by +0.048 CIDEr on average, and the result replicates on three seeds that took no part in the tuning.

Picks: prior LM `all`, a = 0.6, b = 0.6, push -2; length control eos -3. Seeds 2 to 4 used these picks unchanged.

| Seed | Plain | Length control | Fusion | Fusion minus length control | FENSE, fusion minus plain |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.188 | 0.228 | 0.278 | +0.049 [+0.034, +0.065] | +0.019 |
| 1 | 0.198 | 0.229 | 0.289 | +0.060 [+0.045, +0.076] | +0.024 |
| 2 | 0.194 | 0.239 | 0.284 | +0.045 [+0.030, +0.061] | +0.023 |
| 3 | 0.199 | 0.243 | 0.291 | +0.048 [+0.033, +0.062] | +0.030 |
| 4 | 0.193 | 0.231 | 0.268 | +0.037 [+0.022, +0.052] | +0.020 |

CIDEr, Clotho evaluation, 1,045 clips. FENSE does not fall on any seed; on seeds 42 and 1 its intervals are clear of zero.

- **Subtracting the prior matters.** Against the best setting without a prior, the fusion is ahead on every seed in CIDEr (+0.019 to +0.030) and in FENSE (+0.014 to +0.025), every interval clear of zero. Without the prior, CIDEr still rises but FENSE stays level with plain decoding.
- **Other metrics agree.** Over the length control, SPIDEr rises +0.021 to +0.036 and SPIDEr-FL +0.020 to +0.034 on every seed; SPICE and METEOR rise too.
- **Meaning beyond length is the weak point.** FENSE over the length control is clear of zero on 3 of 5 seeds.
- **The length push adds no CIDEr** (every seed within 0.011 of the best setting without one).

## Stage 3: the fusion on top of retrieval, AudioCaps to Clotho

The fusion stacks on retrieval with either retriever, adding +0.066 to +0.069 CIDEr over retrieval with a tuned length control.

Arms: D is the retrieval captioner with Clotho captions in its prompt, plain; D' adds the tuned length control; E adds the tuned fusion. Picks for both families: a = 0.6, b = 0.9, push -3; length control eos -3.

| Family, seed | D | D' | E | E minus D' | FENSE, E minus D' |
| --- | --- | --- | --- | --- | --- |
| KR-laion, 42 | 0.242 | 0.283 | 0.351 | +0.069 [+0.050, +0.088] | +0.010 |
| KR-laion, 1 | 0.244 | 0.296 | 0.364 | +0.068 [+0.047, +0.089] | +0.007 |
| KR-drcap, 42 | 0.236 | 0.289 | 0.355 | +0.066 [+0.047, +0.085] | +0.006 |
| KR-drcap, 1 | 0.231 | 0.280 | 0.347 | +0.067 [+0.047, +0.087] | +0.001 |

CIDEr, Clotho evaluation, 1,045 clips. No FENSE interval falls below zero.

- **Other metrics agree.** SPIDEr +0.037 to +0.041; SPICE and METEOR +0.008 to +0.013; every interval clear of zero.
- **The fusion alone is level with retrieval alone on CIDEr** (-0.012 to +0.010), but lower on FENSE (-0.010 to -0.015). Retrieval brings content; the fusion brings Clotho's wording; E has both.
- **Not copying.** At most 0.3% of captions equal a caption in the prompt, and at most 1.3% equal any datastore caption. E beats copying the top retrieved caption by +0.088 to +0.124.
- **The retriever hardly matters to the captioners.** KR-drcap minus KR-laion: -0.017 to +0.009 across arms, every interval across zero.

## Stage 4: Clotho to AudioCaps

In the reverse direction the fusion beats the tuned length control by +0.078 CIDEr over five seeds, but adds only about +0.025 on top of retrieved AudioCaps captions, which the rule reads as redundant.

Captioners trained on Clotho development captions: Clotho evaluation CIDEr 0.375 (sd 0.012) for K0 and 0.418 (sd 0.005) for KR-drcap over five seeds. Picks, tuned on AudioCaps validation: K0 a = 0.6, b = 0.6, push +1, length control eos +3; KR-drcap a = 0.6, b = 0.9, no push, length control eos +1.

| Seed | K0 plain | K0 length control | K0 fusion | K0: fusion minus length control | KR: fusion minus length control |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.310 | 0.340 | 0.412 | +0.072 [+0.043, +0.102] | +0.012 [-0.018, +0.042] |
| 1 | 0.277 | 0.280 | 0.383 | +0.103 [+0.075, +0.133] | +0.027 [-0.003, +0.058] |
| 2 | 0.318 | 0.329 | 0.393 | +0.064 [+0.034, +0.095] | +0.042 [+0.012, +0.074] |
| 3 | 0.293 | 0.316 | 0.398 | +0.082 [+0.054, +0.113] | +0.028 [-0.003, +0.059] |
| 4 | 0.294 | 0.308 | 0.380 | +0.072 [+0.042, +0.103] | +0.015 [-0.018, +0.047] |

CIDEr, AudioCaps test, 975 clips. KR-drcap means: plain 0.499, length control 0.503, fusion 0.527.

- **K0: transfers, and replicates.** All five seeds meet the rule, FENSE rises over plain on every seed, and SPIDEr-FL rises +0.040 to +0.066 over the length control.
- **The length control transferred badly from validation to test.** It writes 5.7 to 6.3 words against test references of about 10.3, and its FENSE falls below plain. The fusion is still +0.075 to +0.106 over plain decoding.
- **KR-drcap: redundant** by the rule on seeds 42 and 1 (both intervals through zero). Seeds 2 to 4 were added afterwards, without a verdict: the gain is positive on all five seeds, clear of zero on one, and FENSE does not move.
- **Retrieval is clearly better than the fusion alone** (-0.099 to -0.132 on every seed). AudioCaps captions in the prompt beat Clotho ones by +0.10 to +0.12.
- **The fusion pulls retrieval captions toward stock phrasing.** 24 to 28% of KR's fused captions equal an AudioCaps training caption word for word, against 6 to 8% for plain decoding.

## What the fusion buys, against in-domain and published numbers

Without retrieval, the fusion closes about half of the gap to an in-domain captioner from AudioCaps to Clotho (49%), and about a fifth from Clotho to AudioCaps (22%), using target-dataset text only.

| | AudioCaps to Clotho | Clotho to AudioCaps |
| --- | --- | --- |
| Plain decoding (K0) | 0.194 | 0.298 |
| Tuned fusion (K0) | 0.282 | 0.393 |
| Retrieval with tuned fusion (KR) | 0.351 to 0.358 | 0.527 |
| In-domain K0, trained on the target dataset | 0.375 | 0.731 |
| Published, source only (Prefix AAC) | 0.192 | 0.211 |
| Published, RECAP with target captions | 0.332 (0.331 in DRCap's table) | 0.359 |
| Published, DRCap | 0.333 | 0.443 (957 clips) |

CIDEr, means over seeds. Gap closed = (fusion - plain) / (in-domain - plain).

- **Our source-only baselines match published ones** from AudioCaps to Clotho (0.194 against 0.192) and exceed them from Clotho to AudioCaps (0.298 against 0.211).
- **Retrieval with the fusion lands above RECAP and DRCap in both directions.** The published systems use other encoders, decoders and datastores, and our BEATs encoder saw AudioSet labels (which cover AudioCaps audio), so these are for orientation only.

## Limits and open items

The results hold for one encoder, one decoder size and one dataset pair, and the main open question is whether the gains are better captions or closer imitation of the target's annotators.

- **Scope.** BEATs fine-tuned on AudioSet labels, a GPT-2 medium decoder, AudioCaps and Clotho only. A published captioner (EnCLAP-base, both directions) is planned as the next test.
- **Style or meaning.** FENSE gains are small, and FENSE over the length control is clear of zero on 3 of 5 stage 2 seeds. A human or LLM-judge comparison of plain and fused captions is still to do.
- **Validation and test differ on AudioCaps.** Validation references average 8.3 words and test references 10.3, so lengths tuned on validation come out short on test.
- **Seeds.** Stage 3 has two seeds per family. Stage 4's KR seeds 2 to 4 were added after its verdict and are reported without one.
- **To check.** About 8 AudioCaps test clips (0.8%) have a reference that also appears word for word among their retrieved training captions; most likely the same short caption written for different clips, not yet checked caption by caption.
- **Not done.** KR-laion in stage 4; retrieval captioners' in-domain numbers on the full 975-clip AudioCaps test.

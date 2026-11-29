"""Style-prior swap: change the phrasing of a trained captioner at decoding
time with a small language model trained on captions only.

Self-contained experiment. It imports from the main project (model loading,
prompt text, scoring) and the main project never imports it. See README.md.
"""

"""The choices that make up the demo, in one place."""

# (name shown on the page, folder in the assets) in the order of the columns
MODELS = (("GPT-2 medium", "gpt2-medium"), ("Qwen2.5-1.5B", "qwen"))

# The finished run behind each folder (seed 42 of each setup).
RUNS = {
    "gpt2-medium": "c_paper_k0_lab5_beats-medium_s42",
    "qwen": "c_paper_k0_lab5_prefix_plr1e-3_wu1_beats-lr2e-5_s42",
}

# Decoding on the page. The reported results use 0; 1 gives captions about a
# word longer and less repetitive, and scores no lower on the test set for
# these two runs. A choice for the demo, not a tuned result.
LENGTH_PENALTY = 1.0

# Hand-picked AudioCaps test clips shown at the top of the page.
EXAMPLE_CLIPS = ("dxow2DcTrwk_70", "9dLLsZVRSZI_110", "0ury8KHQdL4_480")

# Where the demo lives on Hugging Face: the private model repo that holds the
# assets folder, and the Space that serves the page.
ASSETS_REPO = "harshg97/audio-captioning-weights"
SPACE_REPO = "harshg97/audio-captioning-demo"

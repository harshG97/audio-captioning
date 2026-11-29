"""From a file to 10 s windows: the same samples training used, and the rules
for short, long and silent clips."""
import numpy as np
import pytest
import soundfile as sf

from data.extract_beats_features import CLIP_SAMPLES, SAMPLE_RATE, load_clip
from demo import audio
from demo.tests.conftest import CLIPS


def noise(seconds, seed=0, scale=0.1):
    return (scale * np.random.default_rng(seed).standard_normal(int(round(seconds * SAMPLE_RATE)))).astype(np.float32)


@pytest.mark.parametrize("clip", list(CLIPS))
def test_the_first_window_is_exactly_what_the_feature_job_reads(world, clip):
    """Longer than, equal to and shorter than 10 s, from 44.1 kHz stereo files."""
    path = str(world["audio"] / f"{clip}.wav")
    waveform, cut = audio.load_audio(path)
    first = audio.windows(waveform)[0]
    assert np.array_equal(first.samples, load_clip(path))
    assert not cut and first.samples.dtype == np.float32 and first.samples.shape == (CLIP_SAMPLES,)
    assert first.looped == (CLIPS[clip][0] < 10.0)


@pytest.mark.parametrize("seconds, spans", [
    (1.0, [(0.0, 1.0)]),
    (3.0, [(0.0, 3.0)]),
    (10.0, [(0.0, 10.0)]),
    (10.5, [(0.0, 10.0)]),                       # the half second is dropped, as the batch job drops it
    (11.9, [(0.0, 10.0)]),
    (12.0, [(0.0, 10.0), (10.0, 12.0)]),
    (25.0, [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]),
    (30.0, [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]),
    (21.0, [(0.0, 10.0), (10.0, 20.0)]),
])
def test_windows(seconds, spans):
    wins = audio.windows(noise(seconds))
    assert [(w.start, w.end) for w in wins] == [pytest.approx(s) for s in spans]
    assert all(w.samples.shape == (CLIP_SAMPLES,) for w in wins)
    assert [w.looped for w in wins] == [end - start < 10.0 for start, end in spans]


def test_a_short_piece_is_repeated_to_fill_ten_seconds():
    clip = noise(25.0)
    last = audio.windows(clip)[-1]
    piece = clip[20 * SAMPLE_RATE:]
    assert np.array_equal(last.samples, np.tile(piece, 2))
    assert np.array_equal(audio.windows(clip)[1].samples, clip[10 * SAMPLE_RATE: 20 * SAMPLE_RATE])


def test_too_short_a_clip_is_refused_with_a_message_for_the_visitor():
    with pytest.raises(audio.AudioError, match="at least 1 s"):
        audio.windows(noise(0.5))


def test_only_the_first_thirty_seconds_are_used(tmp_path):
    sf.write(tmp_path / "long.wav", noise(45.0), SAMPLE_RATE)
    sf.write(tmp_path / "exact.wav", noise(30.0), SAMPLE_RATE)
    waveform, cut = audio.load_audio(str(tmp_path / "long.wav"))
    assert cut and waveform.size == 30 * SAMPLE_RATE
    assert np.allclose(waveform, noise(45.0)[: 30 * SAMPLE_RATE], atol=1e-4)
    waveform, cut = audio.load_audio(str(tmp_path / "exact.wav"))
    assert not cut and waveform.size == 30 * SAMPLE_RATE
    assert len(audio.windows(waveform)) == 3


def test_stereo_at_another_rate_becomes_mono_16k(tmp_path):
    sr = 22050
    t = np.arange(sr * 4) / sr
    sf.write(tmp_path / "s.wav", np.stack([np.sin(2 * np.pi * 440 * t), np.zeros_like(t)], axis=1), sr)
    waveform, _ = audio.load_audio(str(tmp_path / "s.wav"))
    assert waveform.ndim == 1 and waveform.size == 4 * SAMPLE_RATE
    assert np.abs(waveform).max() == pytest.approx(0.5, abs=0.02)           # the mean of the two channels


def test_silence_is_flagged_and_a_quiet_room_is_not():
    assert audio.is_near_silent(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert audio.is_near_silent(noise(1.0, scale=1e-5))
    assert not audio.is_near_silent(noise(1.0, scale=1e-3))                 # about -60 dBFS
    clip = np.concatenate([noise(10.0), np.zeros(10 * SAMPLE_RATE, dtype=np.float32), noise(5.0)])
    assert [w.near_silent for w in audio.windows(clip)] == [False, True, False]


def test_unreadable_and_empty_files(tmp_path):
    (tmp_path / "junk.wav").write_bytes(b"this is not audio")
    with pytest.raises(audio.AudioError, match="could not read"):
        audio.load_audio(str(tmp_path / "junk.wav"))
    sf.write(tmp_path / "empty.wav", np.zeros(0, dtype=np.float32), SAMPLE_RATE)
    with pytest.raises(audio.AudioError, match="empty"):
        audio.load_audio(str(tmp_path / "empty.wav"))

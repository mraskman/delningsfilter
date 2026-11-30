"""
test_audio_engine.py
====================
Headless pytest-svit för audio_engine.py + filter_core.py.
Kräver varken skärm eller fysiskt ljudkort.
Kör med: pytest test_audio_engine.py -v
"""

import math
import numpy as np
import pytest
import soundfile as sf

from filter_core import Crossover
from audio_engine import AudioEngine, AudioLoadError, SAMPLE_RATE, BLOCK_SIZE


def test_audio_engine_starts_at_minus_12_db():
    eng = AudioEngine()
    # Verifiera att startvolymen aldrig är 0 dB utan -12 dB
    assert eng._master_gain_db == pytest.approx(-12.0)


def test_tone_generators_produce_valid_stereo():
    flt = Crossover(impedance_ohm=8.0)
    eng = AudioEngine(initial_sos=flt.get_sos(sample_rate=SAMPLE_RATE))
    eng._is_playing = True
    eng.set_bypass(True)  # Testa källorna rent först

    for mode in ("sine", "sweep", "pink", "white"):
        eng.set_source_mode(mode)
        block = eng.process_block(BLOCK_SIZE)
        assert block.shape == (BLOCK_SIZE, 2)
        assert np.all(np.isfinite(block))
        assert np.max(np.abs(block)) > 1e-4


def test_load_wav_and_resample_mono_to_stereo(tmp_path):
    # Skapa en 44.1 kHz mono-WAV på 0.5 sekunder
    sr_in = 44100
    t = np.arange(int(0.5 * sr_in)) / sr_in
    mono = 0.4 * np.sin(2.0 * math.pi * 1000.0 * t)
    wav_path = tmp_path / "test_mono_44k.wav"
    sf.write(str(wav_path), mono, sr_in)

    eng = AudioEngine()
    info = eng.load_file(str(wav_path))
    assert info.original_sample_rate == 44100
    assert info.channels == 1
    assert eng._file_data.shape[1] == 2
    assert info.duration_s == pytest.approx(0.5, abs=0.01)

    eng._is_playing = True
    blk = eng.process_block(BLOCK_SIZE)
    assert np.allclose(blk[:, 0], blk[:, 1])  # Mono ska ge samma i L och R


def test_missing_file_raises_clear_error():
    eng = AudioEngine()
    with pytest.raises(AudioLoadError):
        eng.load_file("/denna/fil/finns/inte.wav")


def test_crossfade_no_click_when_changing_capacitor_and_impedance():
    flt = Crossover(impedance_ohm=8.0)
    flt.set_bas([])
    flt.set_mellan([])
    flt.set_diskant([{"typ": "serie_C", "varde_uF": 2.2}])

    eng = AudioEngine(initial_sos=flt.get_sos(sample_rate=SAMPLE_RATE))
    eng.set_source_mode("sine")
    eng.set_sine_freq(2000.0)
    eng.set_listen_mode("diskant")
    eng._is_playing = True

    # Värm upp filtret några block
    prev_last = 0.0
    for _ in range(5):
        blk = eng.process_block(BLOCK_SIZE)
        prev_last = blk[-1, 0]

    # Byt kondensator 2.2 µF -> 10 µF och impedans 8.0 -> 5.5 ohm mitt under spelning
    flt.set_diskant([{"typ": "serie_C", "varde_uF": 10.0}])
    flt.set_impedance(5.5)
    eng.update_filter_sos(flt.get_sos(sample_rate=SAMPLE_RATE))

    fade_blk = eng.process_block(BLOCK_SIZE)
    # Max sample-till-sample-hopp över skarven måste vara mjukt (inga klick/spikar!)
    seam_jump = abs(fade_blk[0, 0] - prev_last)
    max_internal_jump = float(np.max(np.abs(np.diff(fade_blk[:, 0]))))
    assert seam_jump < 0.05
    assert max_internal_jump < 0.08


def test_bypass_and_solo_routing():
    flt = Crossover(impedance_ohm=8.0)
    # Bas LP ~444 Hz, Diskant HP ~3700 Hz
    eng = AudioEngine(initial_sos=flt.get_sos(sample_rate=SAMPLE_RATE))
    eng.set_source_mode("sine")
    eng.set_sine_freq(60.0)  # Låg baston!
    eng._is_playing = True

    # Diskant solo vid 60 Hz ska vara nästan knäpptyst
    eng.set_listen_mode("diskant")
    for _ in range(5):
        blk_t = eng.process_block(BLOCK_SIZE)
    assert np.max(np.abs(blk_t)) < 1e-3

    # True Bypass vid 60 Hz ska släppa igenom tonen fullt (även om listen_mode var diskant)
    eng.set_bypass(True)
    for _ in range(3):
        blk_bp = eng.process_block(BLOCK_SIZE)
    assert np.max(np.abs(blk_bp)) > 0.04


def test_soft_limiter_protects_output():
    eng = AudioEngine()
    eng.set_source_mode("sine")
    eng.set_sine_freq(1000.0)
    eng.set_bypass(True)
    eng.set_input_gain(12.0)   # Hög ingång +12 dB
    eng.set_master_gain(0.0)   # Max master 0 dB
    eng._is_playing = True

    blk = eng.process_block(BLOCK_SIZE)
    assert np.max(np.abs(blk)) < 1.0  # Aldrig hård klippning över 1.0
    assert eng.get_status().limiter_active is True
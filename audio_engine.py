"""
audio_engine.py
===============
Realtids-ljudmotor i 48 kHz stereo för passivt delningsfilter.
Innehåller ingen egen filtermatematik – tar alltid SOS från filter_core.
Inga GUI-beroenden (PyQt6/PyQtGraph) får importeras här.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy import signal

WAYS = ("bas", "mellan", "diskant")
SAMPLE_RATE = 48000
BLOCK_SIZE = 1024  # 1024 / 48000 = 21.33 ms crossfade-fönster

# Julius O. Smith / Paul Kellet 1/f rosa-brus-filter (endast för bruskälla)
_PINK_B = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float64)
_PINK_A = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float64)


class AudioLoadError(Exception):
    """Tydligt användarfel vid inläsning av ljudfil."""


@dataclass
class AudioFileInfo:
    path: str
    name: str
    original_sample_rate: int
    channels: int
    duration_s: float


@dataclass
class AudioStatus:
    is_playing: bool
    is_paused: bool
    source_mode: str
    position_s: float
    duration_s: float
    peak_db: float
    rms_db: float
    limiter_active: bool
    file_name: str
    last_error: str


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _lin_to_db(lin: float) -> float:
    return float(20.0 * math.log10(max(lin, 1e-8)))


def _apply_soft_limiter(
    x: np.ndarray, threshold: float = 0.85, ceiling: float = 0.98
) -> tuple[np.ndarray, bool]:
    """Mjuk tanh-baserad limiter ovanför -1.4 dBFS så utgången aldrig klipper hårt."""
    abs_x = np.abs(x)
    if not np.any(abs_x > threshold):
        return x, False
    headroom = ceiling - threshold
    over = np.maximum(0.0, abs_x - threshold)
    compressed = threshold + headroom * np.tanh(over / headroom)
    y = np.where(abs_x > threshold, np.sign(x) * compressed, x)
    return y, True


def _load_audio_file_48k_stereo(path: str) -> tuple[np.ndarray, AudioFileInfo]:
    """Läser WAV/FLAC/MP3 till float64 stereo @ 48000 Hz."""
    p = Path(path)
    if not p.exists():
        raise AudioLoadError(f"Filen hittades inte: {path}")

    ext = p.suffix.lower()
    data: np.ndarray | None = None
    orig_sr = SAMPLE_RATE
    orig_ch = 2

    try:
        info = sf.info(str(p))
        orig_sr = int(info.samplerate)
        orig_ch = int(info.channels)
        data, _ = sf.read(str(p), dtype="float64", always_2d=True)
    except Exception as sf_err:
        if ext == ".mp3":
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin is None:
                raise AudioLoadError(
                    "Kunde inte läsa MP3-filen med soundfile och 'ffmpeg' hittades inte i systemet.\n"
                    "Installera ffmpeg (sudo apt install ffmpeg) eller använd WAV/FLAC."
                ) from sf_err
            try:
                cmd = [
                    ffmpeg_bin,
                    "-v", "error",
                    "-i", str(p),
                    "-f", "f64le",
                    "-acodec", "pcm_f64le",
                    "-ac", "2",
                    "-ar", str(SAMPLE_RATE),
                    "pipe:1",
                ]
                proc = subprocess.run(cmd, capture_output=True, check=True)
                raw = np.frombuffer(proc.stdout, dtype=np.float64)
                if len(raw) < 2:
                    raise AudioLoadError("MP3-filen verkade vara tom eller skadad.")
                data = raw.reshape(-1, 2).copy()
                orig_sr = SAMPLE_RATE
                orig_ch = 2
            except subprocess.CalledProcessError as ff_err:
                stderr = ff_err.stderr.decode("utf-8", errors="ignore").strip()
                raise AudioLoadError(f"ffmpeg kunde inte avkoda MP3-filen:\n{stderr}") from ff_err
        else:
            raise AudioLoadError(f"Kunde inte läsa ljudfilen '{p.name}': {sf_err}") from sf_err

    if data is None or data.shape[0] == 0:
        raise AudioLoadError(f"Ljudfilen '{p.name}' innehåller inget ljud.")

    # Mono -> stereo, >2 kanaler -> de 2 första
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2].copy()

    # Omsampla till 48 000 Hz vid behov
    if orig_sr != SAMPLE_RATE:
        g = math.gcd(orig_sr, SAMPLE_RATE)
        up = SAMPLE_RATE // g
        down = orig_sr // g
        data = signal.resample_poly(data, up, down, axis=0)

    data = np.ascontiguousarray(data, dtype=np.float64)
    duration_s = float(data.shape[0]) / float(SAMPLE_RATE)
    file_info = AudioFileInfo(
        path=str(p),
        name=p.name,
        original_sample_rate=orig_sr,
        channels=orig_ch,
        duration_s=duration_s,
    )
    return data, file_info


class _FilterBankState:
    """Innehåller en komplett ögonblicksbild av SOS och filtertillstånd (zi) per väg."""

    def __init__(self, sos_dict: Dict[str, np.ndarray], bypass: bool) -> None:
        self.bypass = bool(bypass)
        self.sos: Dict[str, np.ndarray] = {}
        self.zi: Dict[str, np.ndarray] = {}
        for w in WAYS:
            s = np.asarray(sos_dict[w], dtype=np.float64)
            if s.ndim == 1:
                s = s.reshape(1, 6)
            self.sos[w] = s
            self.zi[w] = np.zeros((s.shape[0], 2, 2), dtype=np.float64)


class AudioEngine:
    """
    Realtids-ljudmotor med 21,3 ms klickfri övergång vid filterändringar,
    True Bypass, Solo/Mute, inbyggd tongenerator och mjuk limiter.
    """

    def __init__(
        self,
        initial_sos: Dict[str, np.ndarray] | None = None,
        sample_rate: int = SAMPLE_RATE,
        blocksize: int = BLOCK_SIZE,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.blocksize = int(blocksize)
        self._lock = threading.Lock()

        if initial_sos is None:
            ident = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
            initial_sos = {w: ident.copy() for w in WAYS}

        self._active_bank = _FilterBankState(initial_sos, bypass=False)
        self._latest_sos: Dict[str, np.ndarray] = {w: np.array(v, dtype=np.float64) for w, v in initial_sos.items()}
        self._pending_bank: _FilterBankState | None = None
        self._fade_old_bank: _FilterBankState | None = None

        # Raised-cosine crossfade ramp för 1024 samples (~21.3 ms)
        t = np.linspace(0.0, math.pi, self.blocksize, endpoint=True)
        self._fade_in = (0.5 * (1.0 - np.cos(t)))[:, None]
        self._fade_out = 1.0 - self._fade_in

        # Uppspelning & källa
        self._stream: sd.OutputStream | None = None
        self._is_playing = False
        self._is_paused = False
        self._source_mode = "file"  # file, sine, sweep, pink, white
        self._loop = True

        # Filbuffert
        self._file_data: np.ndarray | None = None
        self._file_info: AudioFileInfo | None = None
        self._file_pos = 0

        # Tongenerator
        self._sine_freq = 1000.0
        self._prev_sine_freq = 1000.0
        self._sine_phase = 0.0
        self._sweep_duration_s = 5.0
        self._sweep_sample = 0
        self._pink_zi = np.zeros((max(len(_PINK_A), len(_PINK_B)) - 1, 2), dtype=np.float64)
        self._rng = np.random.default_rng(12345)

        # Gain, routing & bypass
        self._input_gain_db = 0.0
        self._master_gain_db = -12.0  # Krav: starta på -12 dB, aldrig 0 dB
        self._bypass = False
        self._listen_mode = "summa"  # summa, bas, mellan, diskant
        self._way_gain_db = {w: 0.0 for w in WAYS}
        self._way_mute = {w: False for w in WAYS}
        self._way_solo = {w: False for w in WAYS}

        # Mätare & felstatus
        self._peak_db = -90.0
        self._rms_db = -90.0
        self._limiter_active = False
        self._last_error = ""

    # ------------------------------------------------------------------
    # Ljudfil & källa
    # ------------------------------------------------------------------

    def load_file(self, path: str) -> AudioFileInfo:
        data, info = _load_audio_file_48k_stereo(path)
        with self._lock:
            self._file_data = data
            self._file_info = info
            self._file_pos = 0
            self._source_mode = "file"
            self._last_error = ""
        return info

    def set_source_mode(self, mode: str) -> None:
        valid = ("file", "sine", "sweep", "pink", "white")
        if mode not in valid:
            raise ValueError(f"Ogiltig ljudkälla '{mode}'. Måste vara en av {valid}.")
        with self._lock:
            self._source_mode = mode
            self._sweep_sample = 0

    def set_sine_freq(self, freq_hz: float) -> None:
        f = max(20.0, min(20000.0, float(freq_hz)))
        with self._lock:
            self._sine_freq = f

    def set_sweep_duration(self, seconds: float) -> None:
        s = float(seconds)
        if s not in (2.0, 5.0, 10.0):
            s = max(1.0, min(30.0, s))
        with self._lock:
            self._sweep_duration_s = s
            self._sweep_sample = 0

    def set_loop(self, enabled: bool) -> None:
        with self._lock:
            self._loop = bool(enabled)

    def seek(self, seconds: float) -> None:
        with self._lock:
            if self._file_data is not None:
                idx = int(max(0.0, seconds) * self.sample_rate)
                self._file_pos = min(idx, max(0, self._file_data.shape[0] - 1))

    # ------------------------------------------------------------------
    # Transport (Play / Pause / Stop)
    # ------------------------------------------------------------------

    def _ensure_stream(self) -> None:
        if self._stream is None:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                channels=2,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()

    def play(self) -> None:
        with self._lock:
            if self._source_mode == "file" and self._file_data is None:
                self._last_error = "Ingen ljudfil laddad. Ladda en fil eller välj tongenerator."
                return
            self._last_error = ""
            self._is_playing = True
            self._is_paused = False
        try:
            self._ensure_stream()
        except Exception as exc:
            with self._lock:
                self._is_playing = False
                self._last_error = f"Kunde inte starta ljudenhet: {exc}"

    def pause(self) -> None:
        with self._lock:
            if self._is_playing:
                self._is_paused = True

    def stop(self) -> None:
        with self._lock:
            self._is_playing = False
            self._is_paused = False
            self._file_pos = 0
            self._sweep_sample = 0
            self._peak_db = -90.0
            self._rms_db = -90.0
            self._limiter_active = False

    def close(self) -> None:
        self.stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    # ------------------------------------------------------------------
    # Filteruppdatering, Bypass & Routing
    # ------------------------------------------------------------------

    def update_filter_sos(self, sos_dict: Dict[str, np.ndarray]) -> None:
        """Schemalägger ett klickfritt byte av SOS-koefficienter från filter_core."""
        with self._lock:
            self._latest_sos = {w: np.array(sos_dict[w], dtype=np.float64) for w in WAYS}
            self._pending_bank = _FilterBankState(self._latest_sos, bypass=self._bypass)

    def set_bypass(self, enabled: bool) -> None:
        with self._lock:
            b = bool(enabled)
            if b != self._bypass:
                self._bypass = b
                self._pending_bank = _FilterBankState(self._latest_sos, bypass=b)

    def set_listen_mode(self, mode: str) -> None:
        if mode not in ("summa", "bas", "mellan", "diskant"):
            raise ValueError(f"Ogiltigt lyssningsläge: {mode}")
        with self._lock:
            self._listen_mode = mode

    def set_way_gain(self, way: str, gain_db: float) -> None:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg: {way}")
        with self._lock:
            self._way_gain_db[way] = max(-30.0, min(12.0, float(gain_db)))

    def set_way_mute(self, way: str, muted: bool) -> None:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg: {way}")
        with self._lock:
            self._way_mute[way] = bool(muted)

    def set_way_solo(self, way: str, solo: bool) -> None:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg: {way}")
        with self._lock:
            self._way_solo[way] = bool(solo)

    def set_input_gain(self, gain_db: float) -> None:
        with self._lock:
            self._input_gain_db = max(-24.0, min(12.0, float(gain_db)))

    def set_master_gain(self, gain_db: float) -> None:
        with self._lock:
            self._master_gain_db = max(-30.0, min(0.0, float(gain_db)))

    def get_status(self) -> AudioStatus:
        with self._lock:
            pos_s = float(self._file_pos) / float(self.sample_rate) if self._file_data is not None else 0.0
            dur_s = self._file_info.duration_s if self._file_info is not None else 0.0
            fname = self._file_info.name if self._file_info is not None else ""
            return AudioStatus(
                is_playing=self._is_playing,
                is_paused=self._is_paused,
                source_mode=self._source_mode,
                position_s=pos_s,
                duration_s=dur_s,
                peak_db=self._peak_db,
                rms_db=self._rms_db,
                limiter_active=self._limiter_active,
                file_name=fname,
                last_error=self._last_error,
            )

    # ------------------------------------------------------------------
    # Ljudgenerering & DSP-blockbehandling (korsningsbar headless)
    # ------------------------------------------------------------------

    def _generate_source_block(self, n_frames: int) -> np.ndarray:
        """Hämtar nästa stereo-block (float64) från vald ljudkälla."""
        if self._source_mode == "file":
            if self._file_data is None:
                return np.zeros((n_frames, 2), dtype=np.float64)

            out = np.zeros((n_frames, 2), dtype=np.float64)
            total = self._file_data.shape[0]
            filled = 0
            while filled < n_frames:
                if self._file_pos >= total:
                    if self._loop:
                        self._file_pos = 0
                    else:
                        self._is_playing = False
                        break
                avail = total - self._file_pos
                take = min(n_frames - filled, avail)
                out[filled : filled + take] = self._file_data[self._file_pos : self._file_pos + take]
                self._file_pos += take
                filled += take
            return out

        elif self._source_mode == "sine":
            f0 = self._prev_sine_freq
            f1 = self._sine_freq
            if abs(f1 - f0) > 1e-6:
                freqs = np.geomspace(f0, f1, n_frames)
                self._prev_sine_freq = f1
            else:
                freqs = np.full(n_frames, f1, dtype=np.float64)
            dphi = 2.0 * math.pi * freqs / float(self.sample_rate)
            phases = self._sine_phase + np.cumsum(dphi)
            self._sine_phase = float(phases[-1] % (2.0 * math.pi))
            mono = 0.25 * np.sin(phases)  # -12 dBFS topp
            return np.column_stack((mono, mono))

        elif self._source_mode == "sweep":
            f_start, f_end = 20.0, 20000.0
            total_samples = max(1, int(self._sweep_duration_s * self.sample_rate))
            k = math.log(f_end / f_start) / self._sweep_duration_s
            idx = (self._sweep_sample + np.arange(n_frames)) % total_samples
            self._sweep_sample = int((self._sweep_sample + n_frames) % total_samples)
            t = idx / float(self.sample_rate)
            phase = 2.0 * math.pi * f_start * (np.exp(k * t) - 1.0) / k
            mono = 0.25 * np.sin(phase)
            # Mjuk 10 ms fade-in / fade-out i ändarna för klickfri loopning
            fade_len = min(int(0.01 * self.sample_rate), total_samples // 4)
            if fade_len > 0:
                env = np.ones_like(mono)
                m_in = idx < fade_len
                m_out = idx >= (total_samples - fade_len)
                env[m_in] = idx[m_in] / float(fade_len)
                env[m_out] = (total_samples - 1 - idx[m_out]) / float(fade_len)
                mono *= env
            return np.column_stack((mono, mono))

        elif self._source_mode == "white":
            return self._rng.normal(0.0, 0.10, size=(n_frames, 2))

        elif self._source_mode == "pink":
            white = self._rng.normal(0.0, 0.35, size=(n_frames, 2))
            pink, self._pink_zi = signal.lfilter(_PINK_B, _PINK_A, white, axis=0, zi=self._pink_zi)
            return pink

        return np.zeros((n_frames, 2), dtype=np.float64)

    def _run_bank(
        self,
        bank: _FilterBankState,
        x: np.ndarray,
        way_gains: Dict[str, float],
    ) -> np.ndarray:
        """Filtrerar stereo-blocket x genom en FilterBankState (eller bypass)."""
        if bank.bypass:
            return x.copy()

        y_sum = np.zeros_like(x, dtype=np.float64)
        for w in WAYS:
            y_w, bank.zi[w] = signal.sosfilt(bank.sos[w], x, axis=0, zi=bank.zi[w])
            g = way_gains[w]
            if g != 0.0:
                y_sum += y_w * g
        return y_sum

    def _active_way_gains(self) -> Dict[str, float]:
        gains: Dict[str, float] = {}
        if self._listen_mode != "summa":
            for w in WAYS:
                gains[w] = _db_to_lin(self._way_gain_db[w]) if w == self._listen_mode else 0.0
            return gains

        any_solo = any(self._way_solo.values())
        for w in WAYS:
            if any_solo:
                active = self._way_solo[w] and not self._way_mute[w]
            else:
                active = not self._way_mute[w]
            gains[w] = _db_to_lin(self._way_gain_db[w]) if active else 0.0
        return gains

    def process_block(self, n_frames: int | None = None) -> np.ndarray:
        """
        Bearbetar ett helt ljudblock (default 1024 samples).
        Kan anropas direkt av både PortAudio-callback och headless-tester.
        """
        n = self.blocksize if n_frames is None else int(n_frames)
        with self._lock:
            if not self._is_playing or self._is_paused:
                self._peak_db = -90.0
                self._rms_db = -90.0
                self._limiter_active = False
                return np.zeros((n, 2), dtype=np.float64)

            x = self._generate_source_block(n) * _db_to_lin(self._input_gain_db)
            way_gains = self._active_way_gains()

            # Hantera klickfri 21.3 ms övergång om ny SOS / Bypass väntar
            if self._pending_bank is not None and self._fade_old_bank is None:
                self._fade_old_bank = self._active_bank
                self._active_bank = self._pending_bank
                self._pending_bank = None

            if self._fade_old_bank is not None:
                y_old = self._run_bank(self._fade_old_bank, x, way_gains)
                y_new = self._run_bank(self._active_bank, x, way_gains)
                if n == self.blocksize:
                    y = y_old * self._fade_out + y_new * self._fade_in
                else:
                    ramp = np.linspace(0.0, 1.0, n)[:, None]
                    y = y_old * (1.0 - ramp) + y_new * ramp
                self._fade_old_bank = None
            else:
                y = self._run_bank(self._active_bank, x, way_gains)

            y *= _db_to_lin(self._master_gain_db)
            y, lim_hit = _apply_soft_limiter(y)

            peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
            rms = float(np.sqrt(np.mean(y**2))) if y.size > 0 else 0.0
            self._peak_db = _lin_to_db(peak)
            self._rms_db = _lin_to_db(rms)
            self._limiter_active = lim_hit
            return y

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        y = self.process_block(frames)
        outdata[:] = y.astype(np.float32)
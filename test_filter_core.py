"""
filter_core.py
==============
Ren matematisk filtermotor för passiva högtalardelningsfilter.
Inga GUI- eller ljudbibliotek får importeras här.

Alla komponentblock kopplas samman elektriskt som ett tvåportsnätverk
(ABCD-matriser) fram till varje vägs individuella resistiva last.
Därefter omvandlas den analoga överföringsfunktionen H(s) till digitala
Second Order Sections (SOS) via bilinjär transform med prewarping.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from scipy import signal

WAYS = ("bas", "mellan", "diskant")
MIN_IMPEDANCE_OHM = 2.0
MAX_IMPEDANCE_OHM = 32.0
MAX_COMPONENTS_PER_WAY = 6
DEFAULT_SAMPLE_RATE = 48000

E12_MANTISSAS = np.array(
    [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2], dtype=float
)


def parse_decimal(value: Any, default: float = 0.0) -> float:
    """Tolkar flyttal med både punkt och komma som decimalavskiljare."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        return default if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(value, str):
        cleaned = value.strip().replace(",", ".")
        if not cleaned:
            return default
        try:
            f = float(cleaned)
            return default if (math.isnan(f) or math.isinf(f)) else f
        except ValueError:
            return default
    return default


def snap_to_e12(value: float, min_val: float = 1e-3, max_val: float = 1e4) -> float:
    """Avrundar ett komponentvärde till närmaste värde i E12-serien."""
    v = max(min_val, min(max_val, float(value)))
    exp = math.floor(math.log10(v))
    candidates = np.concatenate(
        [
            E12_MANTISSAS * (10.0 ** (exp - 1)),
            E12_MANTISSAS * (10.0**exp),
            E12_MANTISSAS * (10.0 ** (exp + 1)),
        ]
    )
    idx = int(np.argmin(np.abs(candidates - v)))
    return float(np.round(candidates[idx], 6))


def lpad_resistors(attenuation_db: float, impedance_ohm: float) -> tuple[float, float]:
    """
    Beräknar seriemotstånd R1 och parallellmotstånd R2 för en konstant-impedans L-pad.
    Returnerar (r_serie_ohm, r_parallell_ohm). Vid 0 dB returneras (0.0, inf).
    """
    db = max(0.0, min(30.0, float(attenuation_db)))
    r_l = max(MIN_IMPEDANCE_OHM, min(MAX_IMPEDANCE_OHM, float(impedance_ohm)))
    if db <= 1e-6:
        return 0.0, math.inf
    k = 10.0 ** (db / 20.0)
    r_serie = r_l * (k - 1.0) / k
    r_parallell = r_l / (k - 1.0)
    return float(r_serie), float(r_parallell)


def default_components() -> dict[str, list[dict[str, Any]]]:
    """Standardförslag: 2:a ordningens 3-vägsfilter (Bas LP, Mellan BP, Diskant HP)."""
    return {
        "bas": [
            {"typ": "serie_L", "varde_mH": 3.9, "dcr_ohm": 0.0},
            {"typ": "parallell_C", "varde_uF": 33.0, "esr_ohm": 0.0},
        ],
        "mellan": [
            {"typ": "serie_C", "varde_uF": 33.0, "esr_ohm": 0.0},
            {"typ": "parallell_L", "varde_mH": 3.9, "dcr_ohm": 0.0},
            {"typ": "serie_L", "varde_mH": 0.47, "dcr_ohm": 0.0},
            {"typ": "parallell_C", "varde_uF": 3.9, "esr_ohm": 0.0},
        ],
        "diskant": [
            {"typ": "serie_C", "varde_uF": 3.9, "esr_ohm": 0.0},
            {"typ": "parallell_L", "varde_mH": 0.47, "dcr_ohm": 0.0},
        ],
    }


def default_polarities() -> dict[str, int]:
    """Standardpolaritet för 2:a ordningens 3-vägsfilter: mellan inverterad för jämn summering."""
    return {"bas": 1, "mellan": -1, "diskant": 1}


@dataclass
class WayAnalysis:
    way: str
    filter_type: str
    fc_hz: float | None
    fc_low_hz: float | None
    fc_high_hz: float | None
    passband_gain_db: float
    notch_f0_hz: float | None
    warnings: list[str]


def _poly_trim(p: np.ndarray) -> np.ndarray:
    trimmed = np.trim_zeros(np.asarray(p, dtype=np.float64), "f")
    return trimmed if len(trimmed) > 0 else np.array([0.0], dtype=np.float64)


def _poly_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _poly_trim(np.polyadd(a, b))


def _poly_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _poly_trim(np.polymul(a, b))


def _abcd_identity() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    one = np.array([1.0], dtype=np.float64)
    zero = np.array([0.0], dtype=np.float64)
    return (one, zero, zero, one, one)


def _abcd_mul(
    m1: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    m2: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a1, b1, c1, d1, q1 = m1
    a2, b2, c2, d2, q2 = m2
    a = _poly_add(_poly_mul(a1, a2), _poly_mul(b1, c2))
    b = _poly_add(_poly_mul(a1, b2), _poly_mul(b1, d2))
    c = _poly_add(_poly_mul(c1, a2), _poly_mul(d1, c2))
    d = _poly_add(_poly_mul(c1, b2), _poly_mul(d1, d2))
    q = _poly_mul(q1, q2)
    return (a, b, c, d, q)


def _abcd_series(n_z: np.ndarray, d_z: np.ndarray):
    zero = np.array([0.0], dtype=np.float64)
    return (_poly_trim(d_z), _poly_trim(n_z), zero, _poly_trim(d_z), _poly_trim(d_z))


def _abcd_shunt(n_z: np.ndarray, d_z: np.ndarray):
    zero = np.array([0.0], dtype=np.float64)
    return (_poly_trim(n_z), zero, _poly_trim(d_z), _poly_trim(n_z), _poly_trim(n_z))


def _cancel_common_roots(
    zeros: np.ndarray, poles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p_list = list(poles)
    kept_z = []
    for zv in zeros:
        best_idx = -1
        best_dist = math.inf
        for idx, pv in enumerate(p_list):
            tol = 1e-6 * max(1.0, abs(pv))
            dist = abs(zv - pv)
            if dist < tol and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            p_list.pop(best_idx)
        else:
            kept_z.append(zv)
    return np.array(kept_z, dtype=np.complex128), np.array(p_list, dtype=np.complex128)


class Crossover:
    """
    Huvudklass för ett 3-vägs passivt delningsfilter (Bas, Mellan, Diskant).
    Stöder både gemensam global impedans och individuell impedans per väg.
    Fullständigt frikopplad från GUI och ljudmotor.
    """

    def __init__(
        self,
        impedance_ohm: float = 8.0,
        use_parasites: bool = False,
        components: dict[str, list[dict[str, Any]]] | None = None,
        polarities: dict[str, int] | None = None,
        way_impedances: dict[str, Any] | None = None,
    ) -> None:
        self._warnings: list[str] = []
        self._impedance_ohm: float = 8.0
        self._way_impedances: dict[str, float] = {w: 8.0 for w in WAYS}
        self.set_impedance(impedance_ohm)

        if way_impedances is not None:
            for way, val in way_impedances.items():
                if way in WAYS:
                    self.set_way_impedance(way, val)

        self._use_parasites: bool = bool(use_parasites)
        self._components: dict[str, list[dict[str, Any]]] = {w: [] for w in WAYS}
        self._polarities: dict[str, int] = default_polarities()

        initial = components if components is not None else default_components()
        for way in WAYS:
            if way in initial:
                self.set_way(way, initial[way])

        if polarities is not None:
            for way, pol in polarities.items():
                if way in WAYS:
                    self.set_polarity(way, pol)

    # ------------------------------------------------------------------
    # Global och per-väg impedans
    # ------------------------------------------------------------------

    def _clamp_impedance(self, value: Any, fallback: float) -> float:
        parsed = parse_decimal(value, default=fallback)
        if parsed < MIN_IMPEDANCE_OHM:
            self._warnings.append(
                f"Impedans {parsed:.2f} ohm är under {MIN_IMPEDANCE_OHM} ohm – klampad till {MIN_IMPEDANCE_OHM} ohm."
            )
            parsed = MIN_IMPEDANCE_OHM
        elif parsed > MAX_IMPEDANCE_OHM:
            self._warnings.append(
                f"Impedans {parsed:.2f} ohm är över {MAX_IMPEDANCE_OHM} ohm – klampad till {MAX_IMPEDANCE_OHM} ohm."
            )
            parsed = MAX_IMPEDANCE_OHM
        return float(parsed)

    @property
    def impedance_ohm(self) -> float:
        return self._impedance_ohm

    def set_impedance(self, value: Any) -> float:
        """Sätter global impedans för alla tre vägarna samtidigt."""
        clamped = self._clamp_impedance(value, fallback=self._impedance_ohm)
        self._impedance_ohm = clamped
        for w in WAYS:
            self._way_impedances[w] = clamped
        return clamped

    def set_way_impedance(self, way: str, value: Any) -> float:
        """Sätter individuell impedans (ohm) för en enskild väg."""
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg '{way}'.")
        clamped = self._clamp_impedance(value, fallback=self._way_impedances[way])
        self._way_impedances[way] = clamped
        return clamped

    def get_way_impedance(self, way: str) -> float:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg '{way}'.")
        return self._way_impedances[way]

    @property
    def use_parasites(self) -> bool:
        return self._use_parasites

    def set_use_parasites(self, enabled: bool) -> None:
        self._use_parasites = bool(enabled)

    def get_warnings(self) -> list[str]:
        return list(self._warnings)

    def clear_warnings(self) -> None:
        self._warnings.clear()

    # ------------------------------------------------------------------
    # Komponenter och polaritet per väg
    # ------------------------------------------------------------------

    def _normalize_component(self, comp: dict[str, Any]) -> dict[str, Any]:
        typ = str(comp.get("typ", "")).strip()
        c = {"typ": typ}

        if typ in ("serie_L", "parallell_L"):
            val = parse_decimal(comp.get("varde_mH", 1.0), default=1.0)
            c["varde_mH"] = max(0.01, min(100.0, val))
            dcr = parse_decimal(comp.get("dcr_ohm", 0.0), default=0.0)
            c["dcr_ohm"] = max(0.0, min(5.0, dcr))
        elif typ in ("serie_C", "parallell_C"):
            val = parse_decimal(comp.get("varde_uF", 10.0), default=10.0)
            c["varde_uF"] = max(0.01, min(1000.0, val))
            esr = parse_decimal(comp.get("esr_ohm", 0.0), default=0.0)
            c["esr_ohm"] = max(0.0, min(2.0, esr))
        elif typ == "serie_R":
            val = parse_decimal(comp.get("varde_ohm", 0.0), default=0.0)
            c["varde_ohm"] = max(0.0, min(100.0, val))
        elif typ == "l_pad":
            if "dampning_db" in comp:
                db = parse_decimal(comp.get("dampning_db", 0.0), default=0.0)
                c["dampning_db"] = max(0.0, min(30.0, db))
            else:
                r1 = parse_decimal(comp.get("r_serie_ohm", 0.0), default=0.0)
                r2 = parse_decimal(comp.get("r_parallell_ohm", math.inf), default=math.inf)
                c["r_serie_ohm"] = max(0.0, min(100.0, r1))
                c["r_parallell_ohm"] = max(0.1, r2) if math.isfinite(r2) else math.inf
        elif typ == "notch_rlc":
            c["varde_mH"] = max(0.01, min(50.0, parse_decimal(comp.get("varde_mH", 0.33), default=0.33)))
            c["varde_uF"] = max(0.01, min(500.0, parse_decimal(comp.get("varde_uF", 6.8), default=6.8)))
            c["varde_ohm"] = max(0.1, min(100.0, parse_decimal(comp.get("varde_ohm", 10.0), default=10.0)))
            c["dcr_ohm"] = max(0.0, min(5.0, parse_decimal(comp.get("dcr_ohm", 0.0), default=0.0)))
            c["esr_ohm"] = max(0.0, min(2.0, parse_decimal(comp.get("esr_ohm", 0.0), default=0.0)))
        else:
            raise ValueError(f"Okänd komponenttyp: '{typ}'")

        return c

    def set_way(self, way: str, components: Iterable[dict[str, Any]]) -> None:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg '{way}'. Måste vara en av {WAYS}.")
        comp_list = [self._normalize_component(c) for c in components]
        if len(comp_list) > MAX_COMPONENTS_PER_WAY:
            self._warnings.append(
                f"Max {MAX_COMPONENTS_PER_WAY} komponentblock tillåts per väg ({way}); överskjutande trunkerades."
            )
            comp_list = comp_list[:MAX_COMPONENTS_PER_WAY]
        self._components[way] = comp_list

    def set_bas(self, components: Iterable[dict[str, Any]]) -> None:
        self.set_way("bas", components)

    def set_mellan(self, components: Iterable[dict[str, Any]]) -> None:
        self.set_way("mellan", components)

    def set_diskant(self, components: Iterable[dict[str, Any]]) -> None:
        self.set_way("diskant", components)

    def get_way(self, way: str) -> list[dict[str, Any]]:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg '{way}'.")
        return copy.deepcopy(self._components[way])

    def set_polarity(self, way: str, polarity: int) -> None:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg '{way}'.")
        self._polarities[way] = -1 if int(polarity) < 0 else 1

    def get_polarity(self, way: str) -> int:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg '{way}'.")
        return self._polarities[way]

    # ------------------------------------------------------------------
    # Analog prototyp H(s) via ABCD-nätverk
    # ------------------------------------------------------------------

    def get_analog_zpk(self, way: str) -> tuple[np.ndarray, np.ndarray, float, list[str]]:
        if way not in WAYS:
            raise ValueError(f"Ogiltig väg '{way}'.")

        local_warnings: list[str] = []
        comps = self._components[way]
        pol = float(self._polarities[way])
        r_load = self._way_impedances[way]

        if not comps:
            return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128), pol, local_warnings

        for c in comps:
            if c["typ"] in ("serie_L", "serie_C", "serie_R", "l_pad", "notch_rlc"):
                break
            elif c["typ"] in ("parallell_L", "parallell_C"):
                local_warnings.append(
                    f"'{c['typ']}' i '{way}' saknar seriekomponent framför sig och påverkar inte spänningen från en ideal källa."
                )

        w_scale = 2.0 * math.pi * 1000.0
        m_total = _abcd_identity()

        for c in comps:
            typ = c["typ"]
            if typ in ("serie_L", "parallell_L"):
                l_scaled = (c["varde_mH"] * 1e-3) * w_scale
                dcr = c["dcr_ohm"] if self._use_parasites else 0.0
                n_z = np.array([l_scaled, dcr], dtype=np.float64)
                d_z = np.array([1.0], dtype=np.float64)
                block = _abcd_series(n_z, d_z) if typ == "serie_L" else _abcd_shunt(n_z, d_z)
                m_total = _abcd_mul(m_total, block)

            elif typ in ("serie_C", "parallell_C"):
                c_scaled = (c["varde_uF"] * 1e-6) * w_scale
                esr = c["esr_ohm"] if self._use_parasites else 0.0
                n_z = np.array([c_scaled * esr, 1.0], dtype=np.float64)
                d_z = np.array([c_scaled, 0.0], dtype=np.float64)
                block = _abcd_series(n_z, d_z) if typ == "serie_C" else _abcd_shunt(n_z, d_z)
                m_total = _abcd_mul(m_total, block)

            elif typ == "serie_R":
                r_val = c["varde_ohm"]
                if r_val > 0.0:
                    m_total = _abcd_mul(
                        m_total,
                        _abcd_series(np.array([r_val], dtype=np.float64), np.array([1.0], dtype=np.float64)),
                    )

            elif typ == "l_pad":
                if "dampning_db" in c:
                    r_ser, r_par = lpad_resistors(c["dampning_db"], r_load)
                else:
                    r_ser = c["r_serie_ohm"]
                    r_par = c["r_parallell_ohm"]

                if r_ser > 0.0:
                    m_total = _abcd_mul(
                        m_total,
                        _abcd_series(np.array([r_ser], dtype=np.float64), np.array([1.0], dtype=np.float64)),
                    )
                if math.isfinite(r_par) and r_par > 0.0:
                    m_total = _abcd_mul(
                        m_total,
                        _abcd_shunt(np.array([r_par], dtype=np.float64), np.array([1.0], dtype=np.float64)),
                    )

            elif typ == "notch_rlc":
                l_scaled = (c["varde_mH"] * 1e-3) * w_scale
                c_scaled = (c["varde_uF"] * 1e-6) * w_scale
                r_val = c["varde_ohm"]
                dcr = c["dcr_ohm"] if self._use_parasites else 0.0
                esr = c["esr_ohm"] if self._use_parasites else 0.0

                p_l = np.array([l_scaled, dcr], dtype=np.float64)
                p_c = np.array([c_scaled * esr, 1.0], dtype=np.float64)
                q_c = np.array([c_scaled, 0.0], dtype=np.float64)
                r_arr = np.array([r_val], dtype=np.float64)

                n_z = _poly_mul(r_arr, _poly_mul(p_l, p_c))
                d_z = _poly_add(
                    _poly_mul(p_l, p_c),
                    _poly_add(_poly_mul(r_arr, p_c), _poly_mul(r_arr, _poly_mul(q_c, p_l))),
                )
                m_total = _abcd_mul(m_total, _abcd_series(n_z, d_z))

        a_p, b_p, _, _, q_p = m_total
        r_arr = np.array([r_load], dtype=np.float64)
        num = _poly_mul(q_p, r_arr)
        den = _poly_add(_poly_mul(a_p, r_arr), b_p)

        while len(num) > 1 and len(den) > 1 and abs(num[-1]) < 1e-14 and abs(den[-1]) < 1e-14:
            num = num[:-1]
            den = den[:-1]

        z_n, p_n, k_n = signal.tf2zpk(num, den)
        z_n, p_n = _cancel_common_roots(z_n, p_n)

        z = z_n * w_scale
        p = p_n * w_scale
        k = float(np.real(k_n)) * (w_scale ** (len(p_n) - len(z_n))) * pol

        if len(p) > 0 and np.any(np.real(p) >= 0.0):
            local_warnings.append(
                f"Extremt komponentvärde i '{way}' gav numerisk instabilitet i analog prototyp; klampad."
            )
            p = np.array(
                [complex(-max(1e-3, -pv.real), pv.imag) for pv in p], dtype=np.complex128
            )

        return z, p, k, local_warnings

    # ------------------------------------------------------------------
    # Digital omvandling: Bilinjär transform -> SOS
    # ------------------------------------------------------------------

    def _choose_prewarp_hz(self, zeros: np.ndarray, poles: np.ndarray, sample_rate: int) -> float | None:
        freqs = []
        for root in np.concatenate([zeros, poles]):
            f = abs(root) / (2.0 * math.pi)
            if 10.0 <= f <= 0.42 * sample_rate:
                freqs.append(f)
        if not freqs:
            return None
        return float(max(freqs))

    def get_way_sos(self, way: str, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        z, p, k, warn = self.get_analog_zpk(way)
        self._warnings.extend(warn)

        if len(z) == 0 and len(p) == 0:
            return np.array([[k, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

        fp = self._choose_prewarp_hz(z, p, sample_rate)
        if fp is not None and fp > 0.0:
            ratio = math.pi * fp / float(sample_rate)
            alpha = math.tan(ratio) / ratio
            z_w = z * alpha
            p_w = p * alpha
            k_w = k * (alpha ** (len(p) - len(z)))
        else:
            z_w, p_w, k_w = z, p, k

        zd, pd, kd = signal.bilinear_zpk(z_w, p_w, k_w, fs=float(sample_rate))

        if len(pd) > 0 and np.any(np.abs(pd) >= 1.0 - 1e-7):
            self._warnings.append(
                f"Digital pol nära eller utanför enhetscirkeln i '{way}' – klampad för stabilitet."
            )
            pd = np.array(
                [pv * ((1.0 - 1e-5) / abs(pv)) if abs(pv) >= 1.0 - 1e-7 else pv for pv in pd],
                dtype=np.complex128,
            )

        sos = signal.zpk2sos(zd, pd, float(np.real(kd)))
        if sos.shape[0] == 0:
            return np.array([[float(np.real(kd)), 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        return np.asarray(sos, dtype=np.float64)

    def get_sos(
        self, way: str | None = None, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> np.ndarray | dict[str, np.ndarray]:
        self._warnings.clear()
        if way is not None:
            return self.get_way_sos(way, sample_rate=sample_rate)
        return {w: self.get_way_sos(w, sample_rate=sample_rate) for w in WAYS}

    # ------------------------------------------------------------------
    # Frekvensgång (alltid beräknad från exakt samma SOS som ljudet!)
    # ------------------------------------------------------------------

    def complex_response(
        self,
        freqs_hz: Iterable[float] | np.ndarray,
        way: str | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> np.ndarray | dict[str, np.ndarray]:
        freqs = np.asarray(freqs_hz, dtype=np.float64)
        worN = 2.0 * math.pi * freqs / float(sample_rate)

        if way is not None:
            sos = self.get_way_sos(way, sample_rate=sample_rate)
            _, h = signal.sosfreqz(sos, worN=worN)
            return h

        self._warnings.clear()
        out: dict[str, np.ndarray] = {}
        h_sum = np.zeros_like(freqs, dtype=np.complex128)
        for w in WAYS:
            sos = self.get_way_sos(w, sample_rate=sample_rate)
            _, h = signal.sosfreqz(sos, worN=worN)
            out[w] = h
            h_sum += h
        out["summa"] = h_sum
        return out

    def frequency_response(
        self,
        freqs_hz: Iterable[float] | np.ndarray,
        way: str | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        db: bool = True,
    ) -> np.ndarray | dict[str, np.ndarray]:
        resp = self.complex_response(freqs_hz, way=way, sample_rate=sample_rate)

        def to_out(h: np.ndarray) -> np.ndarray:
            mag = np.abs(h)
            if db:
                return 20.0 * np.log10(np.maximum(mag, 1e-8))
            return mag

        if isinstance(resp, dict):
            return {k: to_out(v) for k, v in resp.items()}
        return to_out(resp)

    def analog_frequency_response(
        self,
        freqs_hz: Iterable[float] | np.ndarray,
        way: str,
        db: bool = True,
    ) -> np.ndarray:
        freqs = np.asarray(freqs_hz, dtype=np.float64)
        z, p, k, _ = self.get_analog_zpk(way)
        _, h = signal.freqs_zpk(z, p, k, worN=2.0 * math.pi * freqs)
        mag = np.abs(h)
        if db:
            return 20.0 * np.log10(np.maximum(mag, 1e-8))
        return mag

    # ------------------------------------------------------------------
    # Analys: brytfrekvens fc
    # ------------------------------------------------------------------

    def analyze_way(
        self, way: str, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> WayAnalysis:
        freqs = np.geomspace(2.0, 0.495 * sample_rate, 2000)
        db = self.frequency_response(freqs, way=way, sample_rate=sample_rate, db=True)
        assert isinstance(db, np.ndarray)

        low_db = float(db[0])
        high_db = float(db[-1])
        peak_db = float(np.max(db))

        notch_f0: float | None = None
        for c in self._components[way]:
            if c["typ"] == "notch_rlc":
                l_h = c["varde_mH"] * 1e-3
                c_f = c["varde_uF"] * 1e-6
                notch_f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))

        def find_crossing(f_arr: np.ndarray, db_arr: np.ndarray, target: float) -> float | None:
            diff = db_arr - target
            for i in range(len(diff) - 1):
                if (diff[i] >= 0 and diff[i + 1] <= 0) or (diff[i] <= 0 and diff[i + 1] >= 0):
                    denom = diff[i + 1] - diff[i]
                    t = 0.0 if abs(denom) < 1e-12 else -diff[i] / denom
                    log_f = math.log10(f_arr[i]) + t * (math.log10(f_arr[i + 1]) - math.log10(f_arr[i]))
                    return float(10.0**log_f)
            return None

        fc_low: float | None = None
        fc_high: float | None = None
        fc_main: float | None = None

        drop_low = peak_db - low_db
        drop_high = peak_db - high_db

        if drop_low < 2.0 and drop_high < 2.0:
            filter_type = "Rak / Dämpare"
            passband_db = float(np.median(db))
        elif drop_low < 2.5 and drop_high >= 2.5:
            filter_type = "Lågpass"
            passband_db = low_db
            fc_high = find_crossing(freqs, db, passband_db - 3.0103)
            fc_main = fc_high
        elif drop_high < 2.5 and drop_low >= 2.5:
            filter_type = "Högpass"
            passband_db = high_db
            fc_low = find_crossing(freqs, db, passband_db - 3.0103)
            fc_main = fc_low
        else:
            filter_type = "Bandpass"
            peak_idx = int(np.argmax(db))
            passband_db = peak_db
            fc_low = find_crossing(freqs[: peak_idx + 1], db[: peak_idx + 1], passband_db - 3.0103)
            fc_high = find_crossing(freqs[peak_idx:], db[peak_idx:], passband_db - 3.0103)
            if fc_low and fc_high:
                fc_main = math.sqrt(fc_low * fc_high)
            else:
                fc_main = fc_low or fc_high

        return WayAnalysis(
            way=way,
            filter_type=filter_type,
            fc_hz=fc_main,
            fc_low_hz=fc_low,
            fc_high_hz=fc_high,
            passband_gain_db=passband_db,
            notch_f0_hz=notch_f0,
            warnings=list(self._warnings),
        )

    # ------------------------------------------------------------------
    # JSON-preset (spara och ladda)
    # ------------------------------------------------------------------

    def to_dict(self, include_zero_parasites: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "impedance_ohm": round(self._impedance_ohm, 4),
            "impedanser": {w: round(self._way_impedances[w], 4) for w in WAYS},
            "polaritet": dict(self._polarities),
            "dcr_esr_aktiv": self._use_parasites,
        }
        for way in WAYS:
            way_list = []
            for c in self._components[way]:
                item = dict(c)
                if not include_zero_parasites:
                    if item.get("dcr_ohm", 0.0) == 0.0:
                        item.pop("dcr_ohm", None)
                    if item.get("esr_ohm", 0.0) == 0.0:
                        item.pop("esr_ohm", None)
                way_list.append(item)
            data[way] = way_list
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Crossover":
        imp = data.get("impedance_ohm", 8.0)
        way_imps = data.get("impedanser", None)
        use_par = bool(data.get("dcr_esr_aktiv", False))
        if "dcr_esr_aktiv" not in data:
            for way in WAYS:
                for c in data.get(way, []):
                    if parse_decimal(c.get("dcr_ohm", 0.0)) > 0.0 or parse_decimal(c.get("esr_ohm", 0.0)) > 0.0:
                        use_par = True
                        break

        comps = {w: data.get(w, []) for w in WAYS}
        pol_raw = data.get("polaritet", {})
        pols = {w: int(pol_raw.get(w, 1)) for w in WAYS}

        return cls(
            impedance_ohm=imp,
            use_parasites=use_par,
            components=comps,
            polarities=pols,
            way_impedances=way_imps,
        )

    @classmethod
    def from_json(cls, json_str: str) -> "Crossover":
        return cls.from_dict(json.loads(json_str))

def test_per_way_impedance_and_json():
    flt = Crossover(impedance_ohm=8.0)
    flt.set_bas([{"typ": "serie_L", "varde_mH": 1.0}])
    flt.set_way_impedance("bas", 4.0)
    flt.set_way_impedance("mellan", "5,5")
    flt.set_way_impedance("diskant", 12.0)

    assert flt.get_way_impedance("bas") == pytest.approx(4.0)
    assert flt.get_way_impedance("mellan") == pytest.approx(5.5)
    assert flt.get_way_impedance("diskant") == pytest.approx(12.0)

    # Bas fc ska nu motsvara 4.0 ohm: 4.0 / (2*pi*1e-3) ~ 636.6 Hz
    info = flt.analyze_way("bas")
    assert info.fc_hz == pytest.approx(4.0 / (2 * math.pi * 1e-3), rel=0.015)

    # Spara och ladda JSON ska bevara varje vägs impedans
    loaded = Crossover.from_json(flt.to_json())
    assert loaded.get_way_impedance("bas") == pytest.approx(4.0)
    assert loaded.get_way_impedance("mellan") == pytest.approx(5.5)
    assert loaded.get_way_impedance("diskant") == pytest.approx(12.0)

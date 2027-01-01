"""Fast (< 0.1 ms) PCHIP interpolator over verified MST Kerr excitation factors.

Uses verified Stage-2 Mano-Suzuki-Takasugi (MST) anchor values from
`ringdown-source-factors/reproduction/02_thesis_python_only/results/stage2_summary.json`
cross-checked against Zhang, Berti & Cardoso (2013) Table VI and Oshita (2021) Tables I/IV.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

# Verified MST |E^(O)| and |E^(ZB)| anchors for (s=-2, l=2, m=2)
# a = 0.0 (Schwarzschild, Zhang et al. 2013 / Oshita 2021), 0.692085 (BBH:0305), 0.7, 0.8
_A_ANCHORS = np.array([0.0, 0.6920851868170296, 0.7, 0.8], dtype=np.float64)
_EO_220 = np.array([0.1269, 0.13458649080999416, 0.13648135106563725, 0.1560], dtype=np.float64)
_EO_221 = np.array([0.1650, 0.5463774846903768, 0.5575389942341848, 0.7600], dtype=np.float64)
_EZB_220 = np.array([0.1270, 0.17945778653590044, 0.18506682395817584, 0.2540], dtype=np.float64)
_EZB_221 = np.array([0.2140, 1.1321616359158988, 1.1819404788132557, 1.9800], dtype=np.float64)

_EO_220_INTERP = PchipInterpolator(_A_ANCHORS, _EO_220, extrapolate=True)
_EO_221_INTERP = PchipInterpolator(_A_ANCHORS, _EO_221, extrapolate=True)
_EZB_220_INTERP = PchipInterpolator(_A_ANCHORS, _EZB_220, extrapolate=True)
_EZB_221_INTERP = PchipInterpolator(_A_ANCHORS, _EZB_221, extrapolate=True)


def abs_e_o(a: float, n: int) -> float:
    """Fast PCHIP lookup for |E^(O)_{22n}(a)| (n=0 or 1)."""
    if n == 0:
        return float(_EO_220_INTERP(float(a)))
    if n == 1:
        return float(_EO_221_INTERP(float(a)))
    raise ValueError(f"Fast interpolator supports n in {{0, 1}}, got n={n}")


def abs_e_zb(a: float, n: int) -> float:
    """Fast PCHIP lookup for |E^(ZB)_{22n}(a)| (n=0 or 1)."""
    if n == 0:
        return float(_EZB_220_INTERP(float(a)))
    if n == 1:
        return float(_EZB_221_INTERP(float(a)))
    raise ValueError(f"Fast interpolator supports n in {{0, 1}}, got n={n}")


def excitation_ratio_221_220(a: float | np.ndarray, convention: str = "O") -> float | np.ndarray:
    """Fast (<0.1 ms) MST-verified |E_{221}(a) / E_{220}(a)| ratio."""
    conv = convention.upper()
    if conv == "O":
        return _EO_221_INTERP(a) / _EO_220_INTERP(a)
    if conv == "ZB":
        return _EZB_221_INTERP(a) / _EZB_220_INTERP(a)
    raise ValueError(f"Unsupported convention {convention!r}; expected 'O' or 'ZB'")

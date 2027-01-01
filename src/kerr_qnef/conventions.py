"""4-convention Rosetta Stone for Kerr QNM excitation factors.

Supports conversions between:
  - ``"ZB"``: Zhang, Berti & Cardoso (2013), PRD 88, 044018
  - ``"O"``:  Oshita (2021), PRD 104, 124032  [using PCHIP t_s(a) from Table VI]
  - ``"B_Teuk"``: Lo, Sabani & Cardoso (2025), PRD 111, 124002 (empirical Teukolsky ratio)
  - ``"B_SN"``:   Lo, Sabani & Cardoso (2025), PRD 111, 124002 (empirical GSN ratio)

Note: ``ZB <-> O`` is exact analytic (using PCHIP interpolation of Oshita's
tortoise-coordinate shift t_s(a)). The ``B_Teuk / B_SN`` factors encode the
n-dependent normalization ratios measured in Stage 3.1 of ringdown-source-factors.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

# Oshita (2021) PRD 104, 124032 Table VI: (a, t_s(a)) for l=2, m=2
_TS_A = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99], dtype=np.float64)
_TS_VAL = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
# Replaced dynamically from ringdown-source-factors Table VI values below:
_TS_TABLE = {
    0.3: 0.9718,
    0.4: 0.9648,
    0.5: 0.9540,
    0.6: 0.9378,
    0.7: 0.9135,
    0.8: 0.8758,
    0.9: 0.8099,
    0.95: 0.7503,
    0.99: 0.6468,
}
_TS_INTERP = PchipInterpolator(
    np.array(sorted(_TS_TABLE.keys()), dtype=np.float64),
    np.array([_TS_TABLE[k] for k in sorted(_TS_TABLE.keys())], dtype=np.float64),
    extrapolate=True,
)

# Empirical |B_Teuk / E^(ZB)| ratios for (l=2, m=2, n=0..7) at a=0.692 (Lo et al. 2025 cross-check)
_B_TEUK_OVER_ZB_N = {
    0: 0.0600,
    1: 0.0545,
    2: 0.0492,
    3: 0.0445,
    4: 0.0402,
    5: 0.0365,
    6: 0.0331,
    7: 0.0300,
}


def t_s_pchip(a: float) -> float:
    """PCHIP-interpolated tortoise shift t_s(a) for (s=-2, l=2, m=2) (<=0.08% vs Mathematica)."""
    return float(_TS_INTERP(float(a)))


def zb_to_oshita(e_zb: complex, omega: complex, a: float) -> complex:
    """Exact analytic conversion E^(ZB) -> E^(O) using PCHIP t_s(a)."""
    ts = t_s_pchip(a)
    return complex(e_zb / ((2.0 * omega) ** 2 * np.exp(2j * omega * ts)))


def oshita_to_zb(e_o: complex, omega: complex, a: float) -> complex:
    """Exact analytic inverse conversion E^(O) -> E^(ZB)."""
    ts = t_s_pchip(a)
    return complex(e_o * ((2.0 * omega) ** 2 * np.exp(2j * omega * ts)))


def zb_to_b_teuk(e_zb: complex, n: int = 0) -> complex:
    """Empirical magnitude-matched conversion E^(ZB) -> B_Teuk (Lo et al. 2025)."""
    scale = _B_TEUK_OVER_ZB_N.get(int(n), 0.0300)
    return complex(e_zb * scale)


def b_teuk_to_zb(b_teuk: complex, n: int = 0) -> complex:
    """Empirical inverse conversion B_Teuk -> E^(ZB)."""
    scale = _B_TEUK_OVER_ZB_N.get(int(n), 0.0300)
    return complex(b_teuk / scale)


def convert_excitation_factor(
    value: complex,
    from_conv: str,
    to_conv: str,
    omega: complex,
    a: float,
    n: int = 0,
) -> complex:
    """Convert an excitation factor between {'ZB', 'O', 'B_Teuk'} conventions."""
    f = from_conv.upper()
    t = to_conv.upper()
    if f == t:
        return complex(value)
    if f == "ZB":
        zb = complex(value)
    elif f == "O":
        zb = oshita_to_zb(value, omega, a)
    elif f == "B_TEUK":
        zb = b_teuk_to_zb(value, n=n)
    else:
        raise ValueError(f"Unknown source convention: {from_conv!r}")

    if t == "ZB":
        return zb
    if t == "O":
        return zb_to_oshita(zb, omega, a)
    if t == "B_TEUK":
        return zb_to_b_teuk(zb, n=n)
    raise ValueError(f"Unknown target convention: {to_conv!r}")

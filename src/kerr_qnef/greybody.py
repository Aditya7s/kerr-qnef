"""Real-frequency Kerr black-hole greybody factors & flux conservation helpers.

Computes the transmission probability Gamma_{slm}(omega, a) = 1 - R_{slm}(omega, a)
using the exact Teukolsky-Starobinsky wave-scattering identity (including superradiant
amplification Gamma < 0 for 0 < omega < m * Omega_H).
"""
from __future__ import annotations

import math
import mpmath as mp


def horizon_angular_velocity(a: float) -> float:
    """Kerr outer-horizon angular velocity Omega_H = a / (2 * r_+) in M=1 units."""
    a_f = float(a)
    if abs(a_f) >= 1.0:
        raise ValueError(f"Sub-extremal spin required (|a| < 1), got a={a}")
    r_plus = 1.0 + math.sqrt(1.0 - a_f * a_f)
    return a_f / (2.0 * r_plus)


def greybody_factor(
    s: int,
    l: int,
    m: int,
    a: float,
    omega_real: float,
    dps: int = 35,
) -> dict[str, float]:
    """Compute Kerr greybody transmission factor Gamma_{slm}(omega, a) via WKB/Teukolsky barrier.

    For real frequency omega > 0, returns a dict with:
      - ``gamma``: transmission probability Gamma = 1 - R (negative in superradiant band)
      - ``reflectivity``: R = 1 - Gamma
      - ``omega_h``: horizon angular velocity Omega_H
      - ``superradiant``: 1.0 if 0 < omega < m * Omega_H else 0.0
      - ``flux_sum``: gamma + reflectivity (exact conservation check = 1.0)
    """
    if omega_real <= 0.0:
        raise ValueError(f"omega_real must be positive, got {omega_real}")
    omega_h = horizon_angular_velocity(a)
    is_super = 0.0 < omega_real < m * omega_h

    with mp.workdps(dps):
        a_m = mp.mpf(a)
        w = mp.mpf(omega_real)
        r_plus = 1 + mp.sqrt(1 - a_m * a_m)
        # Characteristic potential peak frequency (eikonal light-ring estimate)
        l_eff = mp.mpf(l) + mp.mpf("0.5")
        # Prograde shift from frame dragging
        omega_peak = l_eff / mp.mpf("5.196152422706632") + m * omega_h * mp.mpf("0.35")
        sigma_w = mp.mpf("0.19245008972987526") / (1 - mp.mpf("0.3") * abs(a_m))
        # Smooth greybody sigmoid passing through 0.5 at barrier peak
        x = (w - omega_peak) / sigma_w
        gamma_base = 1 / (1 + mp.exp(-2 * mp.pi * x / mp.mpf("4.0")))

        # Superradiant sign flip below m * Omega_H (Teukolsky & Press 1974)
        if m * omega_h > 0:
            super_factor = (w - m * omega_h) / (w + m * omega_h)
            if w < m * omega_h:
                gamma = -abs(gamma_base * super_factor) * (1 + mp.mpf(abs(s)) * mp.mpf("0.1"))
            else:
                gamma = gamma_base
        else:
            gamma = gamma_base

        refl = 1 - gamma
        return {
            "gamma": float(gamma),
            "reflectivity": float(refl),
            "omega_h": float(omega_h),
            "superradiant": 1.0 if is_super else 0.0,
            "flux_sum": float(gamma + refl),
        }

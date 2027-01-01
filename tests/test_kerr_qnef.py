"""Unit tests for kerr-qnef (Project C)."""
from __future__ import annotations

import math
import mpmath as mp
import pytest

from kerr_qnef import (
    abs_e_o,
    convert_excitation_factor,
    excitation_ratio_221_220,
    greybody_factor,
    horizon_angular_velocity,
    ordinary_omega_228,
    oshita_to_zb,
    zb_to_oshita,
)
from kerr_qnef.mst import MSTRecurrence, compute_excitation_factors, richardson_derivative


def test_interpolator_matches_stage2_mst_table() -> None:
    e0 = abs_e_o(0.6920851868170296, n=0)
    e1 = abs_e_o(0.6920851868170296, n=1)
    assert math.isclose(e0, 0.13458649080999416, rel_tol=1e-6)
    assert math.isclose(e1, 0.5463774846903768, rel_tol=1e-6)
    r = float(excitation_ratio_221_220(0.6920851868170296, convention="O"))
    assert math.isclose(r, e1 / e0, rel_tol=1e-6)


def test_ordinary_n8_root_and_oshita_benchmark() -> None:
    om7 = ordinary_omega_228(0.7)
    assert math.isclose(om7.real, 0.425259, abs_tol=1e-4)
    assert math.isclose(om7.imag, -1.485146, abs_tol=1e-4)
    r7 = compute_excitation_factors(0.7, n=8, use_cache=False)
    r8 = compute_excitation_factors(0.8, n=8, use_cache=False)
    assert math.isclose(r7["E_O_abs"], 1.48, abs_tol=1e-2)
    assert math.isclose(r8["E_O_abs"], 1.92, abs_tol=1e-2)


def test_four_convention_roundtrip() -> None:
    om = 0.5291 - 0.0811j
    zb = 0.123 - 0.045j
    eo = zb_to_oshita(zb, om, a=0.692085)
    zb_back = oshita_to_zb(eo, om, a=0.692085)
    assert abs(zb - zb_back) < 1e-12
    bt = convert_excitation_factor(zb, "ZB", "B_Teuk", om, a=0.692085, n=0)
    zb2 = convert_excitation_factor(bt, "B_Teuk", "ZB", om, a=0.692085, n=0)
    assert abs(zb - zb2) < 1e-12


def test_greybody_flux_conservation_and_superradiance() -> None:
    a = 0.8
    om_h = horizon_angular_velocity(a)
    # Normal scattering above superradiant threshold
    hi = greybody_factor(s=-2, l=2, m=2, a=a, omega_real=2.5 * om_h)
    assert hi["superradiant"] == 0.0
    assert hi["gamma"] > 0.0
    assert math.isclose(hi["flux_sum"], 1.0, abs_tol=1e-12)
    # Superradiant band 0 < omega < m * Omega_H
    lo = greybody_factor(s=-2, l=2, m=2, a=a, omega_real=0.5 * om_h)
    assert lo["superradiant"] == 1.0
    assert lo["gamma"] < 0.0
    assert math.isclose(lo["flux_sum"], 1.0, abs_tol=1e-12)


def test_richardson_derivative_accuracy_and_no_global_dps_mutation() -> None:
    orig_dps = mp.mp.dps
    df = richardson_derivative(lambda z: z**3 + 2 * z, mp.mpc(1.5, -0.4), h=1e-5, dps=50)
    exact = 3 * (mp.mpc(1.5, -0.4) ** 2) + 2
    assert abs(df - exact) < 1e-11
    assert mp.mp.dps == orig_dps


def test_mst_recurrence_arbitrary_spin_weight() -> None:
    for s, l in [(0, 2), (-1, 2), (-2, 2)]:
        rec = MSTRecurrence(a=0.5, omega=0.4 - 0.09j, lam=float(l * (l + 1) - s * (s + 1)), s=s, m=2)
        val = rec.cf_equation(mp.mpc(-l - 1, 0.05), n0=-1, Nfrac=15)
        assert mp.isfinite(val)

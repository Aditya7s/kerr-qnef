"""Pure-Python Kerr QNM excitation factors & greybody factors via the MST formalism."""
from .conventions import (
    zb_to_oshita,
    oshita_to_zb,
    zb_to_b_teuk,
    b_teuk_to_zb,
    convert_excitation_factor,
)
from .mst import (
    MSTRecurrence,
    compute_excitation_factors,
    ordinary_omega_228,
)
from .interpolator import abs_e_o, abs_e_zb, excitation_ratio_221_220
from .greybody import greybody_factor, horizon_angular_velocity

__version__ = "0.1.1"

__all__ = [
    "MSTRecurrence",
    "compute_excitation_factors",
    "ordinary_omega_228",
    "abs_e_o",
    "abs_e_zb",
    "excitation_ratio_221_220",
    "greybody_factor",
    "horizon_angular_velocity",
    "zb_to_oshita",
    "oshita_to_zb",
    "zb_to_b_teuk",
    "b_teuk_to_zb",
    "convert_excitation_factor",
]

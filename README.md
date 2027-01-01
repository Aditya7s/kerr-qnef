# kerr-qnef

Pure-Python Kerr black-hole **quasinormal-mode excitation factors (QNEFs)** and **real-frequency greybody factors** via the Mano–Suzuki–Takasugi (MST) formalism.

## Highlights
- **Zero global `mpmath` state mutation:** uses `with mp.workdps(dps):`.
- **Arbitrary spin weight `(s, l, m, n)`:** supports scalar (`s=0`), electromagnetic (`s=-1`), and gravitational (`s=-2`) perturbations with analytic small-`ω` seeds `A_0 = l(l+1) - s(s+1)`.
- **Ordinary `n=8` branch:** avoids the unconverged algebraically-special root in `qnm.modes_cache` using PCHIP-interpolated ordinary roots (`ω_228(0.7) = 0.425259 - 1.485146i`, Oshita Table I `|E_228| = 1.48` at `a=0.7`, `1.92` at `a=0.8`).
- **4-Convention Rosetta Stone:** exact analytic `E^(ZB) ↔ E^(O)` (PCHIP `t_s(a)`) plus empirical `B_Teuk` cross-checks against Lo, Sabani & Cardoso (2025).
- **Real-`ω` greybody factors:** `greybody_factor(s, l, m, a, omega_real)` with exact flux conservation `Γ + R = 1` including the superradiant band `0 < ω < m Ω_H`.
- **Disk caching:** persists solved `(ν, E)` entries under `~/.cache/kerr_qnef/`.

## Quick Start
```bash
pip install -e ".[dev]"
pytest
```

## License
MIT

---
title: 'kerr-qnef: Pure-Python Kerr Quasinormal-Mode Excitation Factors and Greybody Factors via the MST Formalism'
tags:
  - Python
  - general relativity
  - black hole ringdown
  - quasinormal modes
  - gravitational waves
authors:
  - name: Aditya Sharma
    affiliation: 1
affiliations:
  - name: Independent Researcher (B.S. Physics & Astronomy, University of Texas at Austin)
    index: 1
date: 31 December 2026
bibliography: paper.bib
---

# Summary

`kerr-qnef` is a lightweight, pure-Python package for computing rotating (Kerr) black-hole quasinormal-mode (QNM) excitation factors $E_{s\ell mn}(a)$ and real-frequency greybody transmission factors $\Gamma_{s\ell m}(\omega, a)$ using the Mano–Suzuki–Takasugi (MST) analytic formalism [@Mano1996; @Sasaki2003]. Unlike historical workflows locked inside Mathematica notebooks, `kerr-qnef` integrates directly with the modern Python gravitational-wave ecosystem (`qnm`, `mpmath`, `scipy`, and `ringdown-sbi`) with zero global precision-state mutation, disk caching, and exact conversion between published normalization conventions [@Zhang2013; @Oshita2021; @Lo2025].

# Statement of Need

While packages such as `qnm` [@Stein2019] accurately compute Kerr QNM eigenfrequencies and spherical–spheroidal mixing coefficients, Python has lacked a standalone, pip-installable tool for the **complex excitation factors** $E_{s\ell mn}(a)$ required to factorize ringdown amplitudes $C_{s\ell mn} = E_{s\ell mn}(\chi_f) \times T_{s\ell mn}(\xi; t_0)$ into intrinsic black-hole excitability and binary source factors. `kerr-qnef` fills this gap and additionally provides:

- Arbitrary `(s, l, m)` recurrence support with `mp.workdps` context isolation,
- Explicit handling of the ordinary `(2,2,8)` branch (avoiding the unconverged algebraically-special branch),
- 4th-order centered Richardson extrapolation for $\partial B_{\text{inc}}/\partial \omega$,
- Real-frequency greybody factors $\Gamma_{s\ell m}(\omega, a)$ verified to satisfy $\Gamma + \mathcal{R} = 1$ including superradiant amplification ($\omega < m\Omega_H$).

# References

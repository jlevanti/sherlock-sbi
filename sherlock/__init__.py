"""
sherlock: emission-line simulator for the Sherlock-SBI project.

usage (from nb/):
    import sys; sys.path.append('..')
    import sherlock
    sherlock.get_lines(tem=15000, logn=6)
"""

from .simulate import (
    O2, S2, O3, H1,
    LINE_ORDER,
    redden,
    get_lines,
    simulate_obs,
    get_prior_bounds,
    get_theta,
    phys_only,
    prior_plot,
)

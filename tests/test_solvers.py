"""Numerical analysis & biological constraint unit tests for solvers and ODE models."""

import numpy as np

from alz_composite_ai.ode_models import (
    ODEParams,
    alzheimers_ode_rhs,
    simulate_patient_ode,
)
from alz_composite_ai.solvers import (
    rk4,
    run_convergence_study,
    solve_scipy_reference,
)


def test_rk4_matches_analytical_exponential_decay():
    """Custom RK4 must match exact exponential decay within tight tolerance (< 1e-6)."""
    k, y_min, y0, t_end = 0.8, 0.5, 0.8, 5.0

    def f_decay(_t: float, y: np.ndarray) -> np.ndarray:
        return -k * (y - y_min)

    t_grid, y_num = rk4(f_decay, (0.0, t_end), [y0], dt=0.05)
    y_exact = y_min + (y0 - y_min) * np.exp(-k * t_grid)

    max_err = np.max(np.abs(y_num[:, 0] - y_exact))
    assert max_err < 1e-6, f"RK4 error too large: {max_err:.2e}"


def test_empirical_convergence_orders():
    """Verify O(dt) slope ~ 1.0 for Explicit Euler and O(dt^4) slope ~ 4.0 for RK4."""
    res = run_convergence_study()
    assert 0.90 <= res["slope_euler"] <= 1.10, (
        f"Unexpected Euler slope: {res['slope_euler']}"
    )
    assert 3.85 <= res["slope_rk4"] <= 4.20, f"Unexpected RK4 slope: {res['slope_rk4']}"


def test_custom_rk4_matches_scipy_on_coupled_alzheimers_ode():
    """Custom irregular-time RK4 must agree with SciPy RK45 on the nonlinear Alzheimer's ODE."""
    params = ODEParams(k_v=0.05, k_c=1.2, v_min=0.55)
    v0, c0 = 0.74, 0.90
    t_eval = np.array([0.0, 1.48, 3.03, 5.19])

    y_custom = simulate_patient_ode(t_eval, v0=v0, c0=c0, params=params, max_dt=0.05)
    _, y_scipy = solve_scipy_reference(
        f=lambda t, y: alzheimers_ode_rhs(t, y, v0=v0, params=params),
        t_span=(0.0, 5.19),
        y0=[v0, c0],
        t_eval=t_eval,
        method="RK45",
    )

    assert np.max(np.abs(y_custom - y_scipy)) < 1e-7


def test_coupled_ode_obeys_biological_monotonicity_and_bounds():
    """Pure mechanistic ODE must never predict brain regrowth or drop below biological floors."""
    params = ODEParams(k_v=0.08, k_c=2.5, v_min=0.55)
    t_dense = np.linspace(0.0, 10.0, 200)
    traj = simulate_patient_ode(t_dense, v0=0.75, c0=0.90, params=params, max_dt=0.05)

    v_traj, c_traj = traj[:, 0], traj[:, 1]
    # Strictly non-increasing brain volume and cognition
    assert np.all(np.diff(v_traj) <= 1e-12)
    assert np.all(np.diff(c_traj) <= 1e-12)
    # Biological lower bounds respected
    assert np.all(v_traj >= params.v_min - 1e-9)
    assert np.all(c_traj >= -1e-9)

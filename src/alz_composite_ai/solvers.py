"""From-scratch NumPy ODE solvers (Explicit Euler & RK4) and numerical verification."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

RHSFunc = Callable[[float, np.ndarray], np.ndarray]


def explicit_euler(
    f: RHSFunc,
    t_span: tuple[float, float],
    y0: np.ndarray | list[float],
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate dy/dt = f(t, y) using 1st-order Explicit Euler."""
    if dt <= 0.0:
        raise ValueError("Time step dt must be strictly positive.")

    t0, t_end = float(t_span[0]), float(t_span[1])
    y_init = np.atleast_1d(np.asarray(y0, dtype=np.float64))
    n_steps = max(1, int(np.ceil((t_end - t0) / dt)))
    t_grid = np.linspace(t0, t_end, n_steps + 1)

    y = np.zeros((n_steps + 1, y_init.size), dtype=np.float64)
    y[0] = y_init

    for i in range(n_steps):
        h = t_grid[i + 1] - t_grid[i]
        y[i + 1] = y[i] + h * np.asarray(f(t_grid[i], y[i]), dtype=np.float64)

    return t_grid, y


def rk4_step(f: RHSFunc, t: float, y: np.ndarray, h: float) -> np.ndarray:
    """Perform a single 4th-order Runge-Kutta step of size h."""
    k1 = np.asarray(f(t, y), dtype=np.float64)
    k2 = np.asarray(f(t + 0.5 * h, y + 0.5 * h * k1), dtype=np.float64)
    k3 = np.asarray(f(t + 0.5 * h, y + 0.5 * h * k2), dtype=np.float64)
    k4 = np.asarray(f(t + h, y + h * k3), dtype=np.float64)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4(
    f: RHSFunc,
    t_span: tuple[float, float],
    y0: np.ndarray | list[float],
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate dy/dt = f(t, y) using 4th-order Runge-Kutta (RK4)."""
    if dt <= 0.0:
        raise ValueError("Time step dt must be strictly positive.")

    t0, t_end = float(t_span[0]), float(t_span[1])
    y_init = np.atleast_1d(np.asarray(y0, dtype=np.float64))
    n_steps = max(1, int(np.ceil((t_end - t0) / dt)))
    t_grid = np.linspace(t0, t_end, n_steps + 1)

    y = np.zeros((n_steps + 1, y_init.size), dtype=np.float64)
    y[0] = y_init

    for i in range(n_steps):
        h = t_grid[i + 1] - t_grid[i]
        y[i + 1] = rk4_step(f, t_grid[i], y[i], h)

    return t_grid, y


def integrate_rk4_at_times(
    f: RHSFunc,
    t_eval: np.ndarray | list[float],
    y0: np.ndarray | list[float],
    max_dt: float = 0.05,
) -> np.ndarray:
    """Integrate from t=0 to arbitrary irregular visit times t_eval >= 0 using RK4."""
    t_arr = np.asarray(t_eval, dtype=np.float64)
    if np.any(t_arr < 0.0):
        raise ValueError("All evaluation times in t_eval must be >= 0.")

    order = np.argsort(t_arr)
    t_sorted = t_arr[order]

    y_curr = np.atleast_1d(np.asarray(y0, dtype=np.float64)).copy()
    t_curr = 0.0
    out_sorted = np.zeros((len(t_sorted), y_curr.size), dtype=np.float64)

    for idx, t_target in enumerate(t_sorted):
        dt_total = t_target - t_curr
        if dt_total > 0.0:
            n_sub = max(1, int(np.ceil(dt_total / max_dt)))
            h = dt_total / n_sub
            for _ in range(n_sub):
                y_curr = rk4_step(f, t_curr, y_curr, h)
                t_curr += h
            t_curr = t_target
        out_sorted[idx] = y_curr

    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out


def solve_scipy_reference(
    f: RHSFunc,
    t_span: tuple[float, float],
    y0: np.ndarray | list[float],
    t_eval: np.ndarray | None = None,
    method: str = "RK45",
) -> tuple[np.ndarray, np.ndarray]:
    """Reference SciPy solver wrapper ('RK45' for non-stiff, 'Radau'/'BDF' for stiff)."""
    sol = solve_ivp(
        f,
        t_span=t_span,
        y0=np.atleast_1d(np.asarray(y0, dtype=np.float64)),
        t_eval=t_eval,
        method=method,
        rtol=1e-10,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(f"SciPy solve_ivp ({method}) failed: {sol.message}")
    return sol.t, sol.y.T


def run_convergence_study(
    dts: np.ndarray | None = None,
    k: float = 0.8,
    y_min: float = 0.5,
    y0: float = 0.8,
    t_end: float = 5.0,
) -> dict[str, np.ndarray | float]:
    """Measure global truncation error vs. dt on analytical exponential decay."""
    if dts is None:
        dts = np.array([0.25, 0.125, 0.0625, 0.03125, 0.015625], dtype=np.float64)

    def f_decay(_t: float, y: np.ndarray) -> np.ndarray:
        return -k * (y - y_min)

    exact_end = y_min + (y0 - y_min) * np.exp(-k * t_end)
    err_euler = np.zeros_like(dts)
    err_rk4 = np.zeros_like(dts)

    for i, dt in enumerate(dts):
        _, ye = explicit_euler(f_decay, (0.0, t_end), [y0], float(dt))
        _, yr = rk4(f_decay, (0.0, t_end), [y0], float(dt))
        err_euler[i] = abs(ye[-1, 0] - exact_end)
        err_rk4[i] = abs(yr[-1, 0] - exact_end)

    slope_euler = float(np.polyfit(np.log(dts), np.log(err_euler), 1)[0])
    slope_rk4 = float(np.polyfit(np.log(dts), np.log(err_rk4), 1)[0])

    return {
        "dts": dts,
        "err_euler": err_euler,
        "err_rk4": err_rk4,
        "slope_euler": slope_euler,
        "slope_rk4": slope_rk4,
    }


def plot_solver_verification(
    save_path: str | Path = "figures/fig1_solver_verification.png",
) -> None:
    """Generate Plot 1: Log-log convergence (left) + Stiff instability demo (right)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    conv = run_convergence_study()
    dts = conv["dts"]
    err_euler = conv["err_euler"]
    err_rk4 = conv["err_rk4"]
    slope_euler = conv["slope_euler"]
    slope_rk4 = conv["slope_rk4"]

    # Stiff test problem: dy/dt = -lambda * y with lambda = 12, dt = 0.18
    # Explicit Euler stability limit is dt < 2 / lambda = 0.1667 -> oscillates & blows up!
    lam = 12.0
    dt_stiff = 0.18
    t_span_stiff = (0.0, 2.5)

    def f_stiff(_t: float, y: np.ndarray) -> np.ndarray:
        return -lam * y

    t_eul, y_eul = explicit_euler(f_stiff, t_span_stiff, [1.0], dt_stiff)
    t_rk4, y_rk4 = rk4(f_stiff, t_span_stiff, [1.0], dt_stiff)
    t_dense = np.linspace(0.0, 2.5, 250)
    t_rad, y_rad = solve_scipy_reference(
        f_stiff, t_span_stiff, [1.0], t_eval=t_dense, method="Radau"
    )
    y_exact_stiff = np.exp(-lam * t_dense)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    # Panel A: Log-log global truncation error
    ax1.loglog(
        dts,
        err_euler,
        "o-",
        linewidth=2,
        label=f"Explicit Euler (slope = {slope_euler:.2f})",
    )
    ax1.loglog(
        dts, err_rk4, "s-", linewidth=2, label=f"Custom RK4 (slope = {slope_rk4:.2f})"
    )
    ax1.set_xlabel(r"Step size $\Delta t$ (years)")
    ax1.set_ylabel(r"Global Error $|y(T) - y_{\mathrm{exact}}(T)|$")
    ax1.set_title("A. Step-Size Convergence Verification")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(frameon=True)

    # Panel B: Explicit Euler blow-up vs RK4 & Stiff Radau
    ax2.plot(t_dense, y_exact_stiff, "k-", linewidth=2.5, label="Analytical Exact")
    ax2.plot(
        t_rad, y_rad[:, 0], "--", linewidth=2, label="SciPy Radau (Implicit Stiff)"
    )
    ax2.plot(
        t_rk4,
        y_rk4[:, 0],
        "s-",
        markersize=4,
        linewidth=1.6,
        label=f"Custom RK4 ($\\Delta t={dt_stiff}$)",
    )
    ax2.plot(
        t_eul,
        y_eul[:, 0],
        "o--",
        markersize=4,
        linewidth=1.4,
        label=f"Explicit Euler ($\\Delta t={dt_stiff}$, unstable)",
    )
    ax2.set_ylim(-2.5, 2.5)
    ax2.set_xlabel("Time $t$")
    ax2.set_ylabel("$y(t)$")
    ax2.set_title(r"B. Stability Demo ($dy/dt = -12y$, $\Delta t > 2/\lambda$)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Plot 1 -> {save_path}")
    print(
        f"Empirical convergence orders | Euler: {slope_euler:.3f} (theory 1.0) | RK4: {slope_rk4:.3f} (theory 4.0)"
    )


if __name__ == "__main__":
    plot_solver_verification()

import numpy as np
from scipy.integrate import solve_bvp

from build_el import build_el


def solve_om_path(a_start, a_end, sig, mu, d, T, n_mesh, tol, max_nodes):
    el = build_el(sig,mu,d)
    acceleration = el["a_ddot_func"]
    dim = el["model"]["dim"]

    a_start = np.asarray(a_start, dtype=float)
    a_end = np.asarray(a_end, dtype=float)

    if dim != 2:
        raise ValueError("This initial guess is written for two modes.")

    if a_start.shape != (2,) or a_end.shape != (2,):
        raise ValueError("a_start and a_end must each have shape (2,).")

    # --------------------------------------------------------
    # OM first-order system: y = [a1, a2, a1_dot, a2_dot]
    # --------------------------------------------------------
    def om_system(t, y):
        q1, q2, v1, v2 = y[0], y[1], y[2], y[3]
        acc1, acc2 = acceleration(q1, q2, v1, v2)
        return np.vstack((v1, v2, acc1, acc2))

    # --------------------------------------------------------
    # Boundary conditions 
    # --------------------------------------------------------
    def bc(ya, yb):
        return np.array([
            ya[0] - a_start[0],
            ya[1] - a_start[1],
            yb[0] - a_end[0],
            yb[1] - a_end[1],
        ])

    # --------------------------------------------------------
    # Original smooth exponential initial guess
    # --------------------------------------------------------
    t_grid = np.linspace(0.0, T, n_mesh)
    y_guess = np.zeros((4, t_grid.size))

    y_guess[0] = a_start[0] * np.exp((mu-1.0 * d) * t_grid)   # a1
    y_guess[1] = a_start[1] * np.exp((mu-4.0 * d) * t_grid)   # a2

    y_guess[2] = np.gradient(y_guess[0], t_grid)  # da1/dt
    y_guess[3] = np.gradient(y_guess[1], t_grid)  # da2/dt
    # --------------------------------------------------------
    # Solve BVP
    # --------------------------------------------------------
    solution = solve_bvp(
        om_system,
        bc,
        t_grid,
        y_guess,
        tol=tol,
        max_nodes=max_nodes,
        verbose=1,
    )

    if not solution.success:
        raise RuntimeError(
            f"OM BVP solver failed: {solution.message}"
        )

    return solution

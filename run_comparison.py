import numpy as np
from solve_deterministic import solve_deterministic
from solve_el import solve_om_path
from compare_plot import compare_paths


def main():
    T = 7.0
    a_start = [0.2, 0.1]
    # Original deterministic initial amplitudes
    N_full = 10
    a_init_full = np.zeros(N_full)
    a_init_full[0] = a_start[0]
    a_init_full[1] = a_start[1]
    n_times = 200
    n_xi = 200
    mu = 0.0
    d = 0.25
    deterministic = solve_deterministic(a_init_full, T, n_times, N_full, n_xi, mu, d)

    # OM solver conditions
    a_end = deterministic["a_matrix"][:2, -1]
    sig = 1.0
    n_mesh = 100
    tol = 1e-3
    max_nodes = 500000
    om_solution = solve_om_path(a_start, a_end, sig, mu, d, T, n_mesh, tol, max_nodes)

    results = compare_paths(
        deterministic=deterministic,
        om_solution=om_solution,
        eps_reg=0,
    )

    return deterministic, om_solution, results


if __name__ == "__main__":
    deterministic, om_solution, results = main()
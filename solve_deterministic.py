import numpy as np


def solve_deterministic(a_init_full,T_end,n_times,N_full,n_xi,mu,d):
    """
    Exact deterministic modal evolution:
        da_k/dt = (mu - k^2) a_k

    Returns
    -------
    t_eval : (n_times,)
    xi_grid : (n_xi,)
    a_matrix : (N_full, n_times)
    E_full : (N_full, n_xi)
    rho_full : (n_times, n_xi)
    """
    t_eval = np.linspace(0.0, T_end, n_times)
    xi_grid = np.linspace(0.0, np.pi, n_xi)
    k_indices = np.arange(1, N_full + 1)
    lambdas = -(k_indices**2)
    rates = (d * lambdas + mu)
    L = np.pi

    if a_init_full.shape != (N_full,):
        raise ValueError(
            f"a_init_full must have shape ({N_full},)."
        )
    
    else:
        a_init_full = np.asarray(a_init_full, dtype=float)

    # Exact amplitudes: a_k(t) = a_k(0) exp[(mu-k^2)t]
    a_matrix = (
        a_init_full[:, None]
        * np.exp(rates[:, None] * t_eval[None, :])
    )

    # Basis functions: E_full[k, x] = sqrt(2/L) cos(k xi)
    E_full = (
        np.sqrt(2.0 / L)
        * np.cos(k_indices[:, None] * xi_grid[None, :])
    )

    # rho_full[t, x] = sum_k a_k(t) E_k(x)
    rho_full = (a_matrix.T @ E_full) + 1/L

    return {
        "t": t_eval,
        "xi": xi_grid,
        "a_matrix": a_matrix,
        "E_full": E_full,
        "rho_full": rho_full,
        "a_init_full": a_init_full,
        "rates": rates,
    }

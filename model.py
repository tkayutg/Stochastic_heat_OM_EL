import sympy as sp


def build_model():
    # State and velocity variables
    a1, a2, a1_dot, a2_dot = sp.symbols(
        "a1 a2 a1_dot a2_dot", real=True
    )
    a = [a1, a2]
    a_dot = [a1_dot, a2_dot]
    dim = len(a)

    # Spatial coordinate and basis functions
    xi = sp.symbols("xi", real=True)
    L = sp.pi

    e = [
        sp.sqrt(2 / L) * sp.cos(xi) ,
        sp.sqrt(2 / L) * sp.cos(2 * xi) ,
    ]
    eps_reg = 0.0
    rho = a1 * e[0] + a2 * e[1] + eps_reg

    # Model parameters
    mu = sp.symbols("mu", real=True, positive=True)
    d = sp.symbols("d", real=True, positive=True)
    lam1 = -1.0
    lam2 = -4.0

    # Deterministic drift: da/dt = f(a)
    f = d * sp.Matrix([
        (mu + lam1) * a1,
        (mu + lam2) * a2,
    ])

    sigma_noise = sp.symbols(
        "sigma_noise", real=True, positive=True
    )

    # Diffusion matrix D(a) 
    D_base = sp.zeros(dim, dim)
    """
    for i in range(dim):
        for j in range(dim):
            D_base[i, j] = sp.integrate(
                e[i] * e[j] * rho**2,
                (xi, 0, L),
            )
    """
    
    for i in range(dim):
            for j in range(dim):
                D_base[i, j] =  sp.integrate(
                    sp.Derivative(e[i], xi) * sp.Derivative(e[j], xi) * rho**2,
                    (xi, 0, sp.pi),
                )
    
    D = 2 * d * sp.simplify(D_base)
    return {
        "a": a,
        "a_dot": a_dot,
        "dim": dim,
        "f": f,
        "D": D,
        "sigma_noise": sigma_noise,
        "parameters": {
            "mu": mu,
            "lam1": lam1,
            "lam2": lam2,
            "eps_reg": eps_reg,
            "d": d,
            "L": L,
        },
    }

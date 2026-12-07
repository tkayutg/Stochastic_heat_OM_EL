import sympy as sp
from model import build_model


def build_el(sig,mu,d):
    model = build_model()

    a = model["a"]
    a_dot = model["a_dot"]
    dim = model["dim"]
    f = model["f"]
    D = model["D"]
    sigma_noise = model["sigma_noise"]
    mu_symbol = model["parameters"]["mu"]
    d_symbol = model["parameters"]["d"]
    
    # Inverse metric and determinant
    g = D.inv()
    det_Q = sp.sqrt(D.det())

    
    Gamma = [[[0 for _ in range(dim)] for _ in range(dim)] for _ in range(dim)]
    for i in range(dim):
        for j in range(dim):
            for k in range(dim):
                Gamma[i][j][k] = sp.Rational(1,2) * sum(
                    D[i, l] * (sp.diff(g[j, l], a[k]) + 
                                    sp.diff(g[l, k], a[j]) - 
                                    sp.diff(g[j, k], a[l]))
                    for l in range(dim)
                )

    
    # Drift correction, using the determinant-weighted form
    c = sp.zeros(dim, 1)

    for i in range(dim):
        correction = sp.Rational(1, 2) * det_Q * sum(
            sp.diff(D[j, i] / det_Q, a[j])
            for j in range(dim)
        )
        c[i] = f[i] - sigma_noise**2 *correction

    c_lower = g * c

    R = sum(
    D[i, j] * (
        sum(sp.diff(Gamma[k][i][j], a[k]) for k in range(dim)) -
        sum(sp.diff(Gamma[k][i][k], a[j]) for k in range(dim)) +
        sum(Gamma[k][k][m] * Gamma[m][i][j] for k in range(dim) for m in range(dim)) -
        sum(Gamma[k][j][m] * Gamma[m][i][k] for k in range(dim) for m in range(dim))
    )
    for i in range(dim) for j in range(dim))
    
    # Effective potential
    kinetic = sp.Rational(1, 2) * (c.T * g * c)[0]

    divergence = sp.Rational(1, 2) * det_Q * sum(
        sp.diff(c[m] / det_Q, a[m])
        for m in range(dim)
    )

    V_eff = kinetic + sigma_noise**2 * divergence + sigma_noise**4 * R / 12

    # Rearranged EL equation for a_ddot
    a_ddot = []

    for r in range(dim):
        christoffel_term = sum(
            Gamma[r][j][k] * a_dot[j] * a_dot[k]
            for j in range(dim)
            for k in range(dim)
        )

        drift_curl = sum(
            D[r, i] * (
                sp.diff(c_lower[j], a[i])
                - sp.diff(c_lower[i], a[j])
            ) * a_dot[j]
            for j in range(dim)
            for i in range(dim)
        )

        force = sum(
            D[r, i] * sp.diff(V_eff, a[i])
            for i in range(dim)
        )

        a_ddot.append(
             -christoffel_term - drift_curl + force
        )
    
    # Substitute the chosen noise amplitude at the end
    a_ddot_num = [
        expr.subs(sigma_noise, sig).subs(mu_symbol, mu).subs(d_symbol,d)
        for expr in a_ddot
    ]
    
    a_ddot_func = sp.lambdify(
        (*a, *a_dot),
        a_ddot_num,
        modules="numpy",
        cse=True,
    )

    return {
        "model": model,
        "a_ddot_func": a_ddot_func,
        "Gamma": Gamma,
        "c": c,
        "R": R,
        "V_eff": V_eff
    }
    

import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display



def compare_paths(
    deterministic,
    om_solution,
    eps_reg=0.0,
    field_times=None,
):
    t_det = deterministic["t"]
    xi = deterministic["xi"]
    a_det = deterministic["a_matrix"]
    rho_det = deterministic["rho_full"]
    L = np.pi

    # The OM solver uses two state variables.
    a_om = om_solution.sol(t_det)[:2]
    E_om = (
        np.sqrt(2.0 / L)
        * np.cos(
            np.arange(1, 3)[:, None] * xi[None, :]
        )
    )

    # Reconstruct OM field using the same two modes.
    # Include eps_reg to match rho in model.py.
    rho_om = a_om.T @ E_om + 1/L

    # --------------------------------------------------------
    # 1. Compare modal amplitudes
    # --------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    for k in range(2):
        axes[k].plot(
            t_det, a_det[k],
            label="Deterministic analytical",
        )
        axes[k].plot(
            t_det, a_om[k],
            "--",
            label="OM Most Likely Path",
        )
        axes[k].set_ylabel(rf"$a_{k+1}(t)$")
        axes[k].grid(True)
        axes[k].legend()

    axes[-1].set_xlabel("Time")
    fig.suptitle("Modal amplitude comparison")
    fig.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # 2. Compare fields at selected times
    # --------------------------------------------------------
    if field_times is None:
        field_times = [
            t_det[0],
            t_det[len(t_det) // 2],
            t_det[-1],
        ]

    fig, axes = plt.subplots(
        1, len(field_times),
        figsize=(5 * len(field_times), 4),
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]

    for ax, time in zip(axes, field_times):
        idx = np.argmin(np.abs(t_det - time))

        ax.plot(
            xi, rho_det[idx],
            label="Deterministic",
        )
        ax.plot(
            xi, rho_om[idx],
            "--",
            label="OM Most Likely Solution",
        )
        ax.set_title(f"t = {t_det[idx]:.3f}")
        ax.set_xlabel(r"$\xi$")
        ax.grid(True)
        ax.legend()

    axes[0].set_ylabel(r"$\rho(\xi,t)$")
    fig.suptitle("Reconstructed field comparison")
    fig.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # 3. Field difference and error diagnostics
    # --------------------------------------------------------
    rho_difference = rho_om - rho_det

    fig, ax = plt.subplots(figsize=(8, 4))
    contour = ax.contourf(
        xi, t_det, rho_difference,
        levels=40,
    )
    fig.colorbar(contour, ax=ax, label=r"$\rho_{\rm OM}-\rho_{\rm det}$")
    ax.set_xlabel(r"$\xi$")
    ax.set_ylabel("Time")
    ax.set_title("Field difference")
    fig.tight_layout()
    plt.show()

    # Modal differences: only the first two modes are in the OM model.
    modal_difference = a_om - a_det[:2]

    modal_rms = np.sqrt(np.mean(modal_difference**2, axis=1))
    field_rms = np.sqrt(np.mean(rho_difference**2))

    print("Modal RMS differences:", modal_rms)
    print("Field RMS difference:", field_rms)
    
    # --------------------------------------------------------
    # Free energy of deterministic and OM solutions
    # --------------------------------------------------------
    def free_energy(rho):
        rho = np.asarray(rho)

        integrand = np.zeros_like(rho)
        mask = rho > 0

        integrand[mask] = rho[mask] * (np.log(rho[mask]) - 1)

        return integrate.simpson(integrand, x=xi)

    f_e_det = np.array([
        free_energy(rho_det[i])
        for i in range(len(t_det))
    ])

    f_e_om = np.array([
        free_energy(rho_om[i])
        for i in range(len(t_det))
    ])

    plt.plot(t_det, f_e_det, label="Deterministic")
    plt.plot(t_det, f_e_om, label="OM MLP")
    plt.xlabel(r"$t$")
    plt.ylabel(r"$F[\rho]$")
    plt.legend(loc="best")
    plt.show()
    # --------------------------------------------------------
    # 5. Animate deterministic vs OM fields on the same plot
    # --------------------------------------------------------

    fig_anim, ax_anim = plt.subplots(figsize=(8, 5))

    rho_min = min(np.min(rho_det), np.min(rho_om))
    rho_max = max(np.max(rho_det), np.max(rho_om))
    padding = 0.05 * max(rho_max - rho_min, 1e-12)

    # Calculate total mass at every time
    mass_det = np.array([
        integrate.simpson(rho, x=xi) for rho in rho_det
    ])

    mass_om = np.array([
        integrate.simpson(rho, x=xi) for rho in rho_om
    ])

    line_det, = ax_anim.plot(
        xi, rho_det[0],
        label="Deterministic analytical",
    )
    line_om, = ax_anim.plot(
        xi, rho_om[0], "--",
        label="OM most likely path",
    )

    ax_anim.set_xlim(xi[0], xi[-1])
    ax_anim.set_ylim(rho_min - padding, rho_max + padding)
    ax_anim.set_xlabel(r"$x$")
    ax_anim.set_ylabel(r"$\rho(x,t)$")
    ax_anim.grid(True)
    ax_anim.legend()

    time_text = ax_anim.set_title("")

    def update(frame):
        line_det.set_ydata(rho_det[frame])
        line_om.set_ydata(rho_om[frame])

        time_text.set_text(
            f"Field comparison: t = {t_det[frame]:.4f} | "
            f"Mass (det) = {mass_det[frame]:.6f} | "
            f"Mass (OM) = {mass_om[frame]:.6f}"
        )

        return line_det, line_om, time_text

    anim = FuncAnimation(
        fig_anim,
        update,
        frames=len(t_det),
        interval=40,
        blit=False,
    )

    plt.tight_layout()
    plt.show()
    
    


    return {
        "a_om": a_om,
        "rho_om": rho_om,
        "modal_difference": modal_difference,
        "rho_difference": rho_difference,
        "modal_rms": modal_rms,
        "field_rms": field_rms,
    }

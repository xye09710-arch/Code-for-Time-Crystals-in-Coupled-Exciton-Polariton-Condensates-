from pathlib import Path
from datetime import datetime
import csv
import time

import numpy as np
import matplotlib

# 使用桌面绘图窗口
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from numba import njit


# ============================================================
# 1. Parameters
# ============================================================

P = 400.0
J_R = 10.0
J_I = 10.0

ETA_R = 3.0e-4

# 扫描 eta_I
N_ETA_I = 30

ETA_I_VALUES = np.linspace(
    2.5e-7,
    1.0e-6,
    N_ETA_I,
)

# 初始条件
X0 = np.array(
    [1.0e-3, 1.0e-3, 0.2 * np.pi],
    dtype=np.float64,
)

# 暂态时间
T_TRANSIENT = 70.0

# Lyapunov 指数积累时间
T_ACCUMULATION = 500.0

# RK4 时间步长
DT = 0.001

# QR 正交化时间间隔
QR_INTERVAL = 0.01

USE_PARAMETER_CONTINUATION = False
CONTINUATION_TRANSIENT = 20.0

SAVE_HISTORY = True
SHOW_PROGRESS = True

AMPLITUDE_EPS = 1.0e-14
QR_DIAGONAL_EPS = 1.0e-300

# Output directory
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

# ============================================================
# 2. Plot style
# ============================================================

plt.ioff()

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 16,
    "axes.labelsize": 19,
    "axes.linewidth": 2.0,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "lines.linewidth": 2.0,
})


def style_axis(ax):
    ax.grid(
        True,
        color="gray",
        linewidth=0.7,
        alpha=0.25,
    )

    ax.tick_params(
        axis="both",
        direction="out",
        width=1.8,
        length=6,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(2.0)


# ============================================================
# 3. Utility functions
# ============================================================

@njit(cache=True)
def wrap_phase_numba(phi):
    """将相位限制到 [-pi, pi)。"""
    return (phi + np.pi) % (2.0 * np.pi) - np.pi


def validate_settings():
    if DT <= 0.0:
        raise ValueError("DT must be positive.")

    if QR_INTERVAL <= 0.0:
        raise ValueError("QR_INTERVAL must be positive.")

    if QR_INTERVAL < DT:
        raise ValueError(
            "QR_INTERVAL must be greater than or equal to DT."
        )

    if T_TRANSIENT < 0.0:
        raise ValueError("T_TRANSIENT cannot be negative.")

    if T_ACCUMULATION <= 0.0:
        raise ValueError("T_ACCUMULATION must be positive.")

    steps_per_qr = int(round(QR_INTERVAL / DT))

    if steps_per_qr < 1:
        raise ValueError(
            "Invalid number of RK4 steps per QR block."
        )

    if not np.isclose(
        steps_per_qr * DT,
        QR_INTERVAL,
        rtol=1.0e-12,
        atol=1.0e-14,
    ):
        raise ValueError(
            "QR_INTERVAL must be an integer multiple of DT.\n"
            f"DT={DT}, QR_INTERVAL={QR_INTERVAL}."
        )


# ============================================================
# 4. Stuart-Landau equations
# ============================================================

@njit(cache=True)
def F_vec_numba(
    x,
    p,
    eta_R,
    eta_I,
    J_R_value,
    J_I_value,
):
    """
    Stuart-Landau amplitude-phase equations.

    x = (R1, R2, phi)
    """
    R1 = x[0]
    R2 = x[1]
    phi = x[2]

    if abs(R1) < AMPLITUDE_EPS:
        raise ValueError(
            "R1 is too close to zero; "
            "amplitude-phase equations are singular."
        )

    if abs(R2) < AMPLITUDE_EPS:
        raise ValueError(
            "R2 is too close to zero; "
            "amplitude-phase equations are singular."
        )

    c = np.cos(phi)
    s = np.sin(phi)

    result = np.empty(3, dtype=np.float64)

    result[0] = (
        R1 * (p - eta_I * R1 * R1)
        + R2 * (J_I_value * c - J_R_value * s)
    )

    result[1] = (
        R2 * (p - eta_I * R2 * R2)
        + R1 * (J_I_value * c + J_R_value * s)
    )

    result[2] = (
        -eta_R * (R1 * R1 - R2 * R2)
        - J_R_value * (R2 / R1 - R1 / R2) * c
        - J_I_value * (R2 / R1 + R1 / R2) * s
    )

    return result


# ============================================================
# 5. Analytic Jacobian
# ============================================================

@njit(cache=True)
def jacobian_numba(
    x,
    p,
    eta_R,
    eta_I,
    J_R_value,
    J_I_value,
):
    R1 = x[0]
    R2 = x[1]
    phi = x[2]

    if abs(R1) < AMPLITUDE_EPS:
        raise ValueError(
            "R1 is too close to zero; Jacobian is singular."
        )

    if abs(R2) < AMPLITUDE_EPS:
        raise ValueError(
            "R2 is too close to zero; Jacobian is singular."
        )

    c = np.cos(phi)
    s = np.sin(phi)

    R1_squared = R1 * R1
    R2_squared = R2 * R2

    J = np.empty((3, 3), dtype=np.float64)

    # 第一行
    J[0, 0] = p - 3.0 * eta_I * R1_squared
    J[0, 1] = J_I_value * c - J_R_value * s
    J[0, 2] = R2 * (-J_I_value * s - J_R_value * c)

    # 第二行
    J[1, 0] = J_I_value * c + J_R_value * s
    J[1, 1] = p - 3.0 * eta_I * R2_squared
    J[1, 2] = R1 * (-J_I_value * s + J_R_value * c)

    # 第三行
    J[2, 0] = (
        -2.0 * eta_R * R1
        + J_R_value
        * (R2 / R1_squared + 1.0 / R2)
        * c
        + J_I_value
        * (R2 / R1_squared - 1.0 / R2)
        * s
    )

    J[2, 1] = (
        2.0 * eta_R * R2
        - J_R_value
        * (1.0 / R1 + R1 / R2_squared)
        * c
        - J_I_value
        * (1.0 / R1 - R1 / R2_squared)
        * s
    )

    J[2, 2] = (
        J_R_value
        * (R2 / R1 - R1 / R2)
        * s
        - J_I_value
        * (R2 / R1 + R1 / R2)
        * c
    )

    return J


# ============================================================
# 6. Combined background and tangent equations
# ============================================================

@njit(cache=True)
def combined_rhs_numba(
    y,
    p,
    eta_R,
    eta_I,
    J_R_value,
    J_I_value,
):
    """
    y[0:3]  = (R1, R2, phi)
    y[3:12] = flattened 3x3 tangent matrix
    """
    x = y[:3]

    dx = F_vec_numba(
        x,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    J = jacobian_numba(
        x,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    Q = y[3:].reshape((3, 3))
    dQ = J @ Q

    result = np.empty(12, dtype=np.float64)

    result[0] = dx[0]
    result[1] = dx[1]
    result[2] = dx[2]
    result[3:] = dQ.reshape(9)

    return result


# ============================================================
# 7. Fixed-step RK4
# ============================================================

@njit(cache=True)
def rk4_step_background(
    x,
    dt,
    p,
    eta_R,
    eta_I,
    J_R_value,
    J_I_value,
):
    k1 = F_vec_numba(
        x,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    k2 = F_vec_numba(
        x + 0.5 * dt * k1,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    k3 = F_vec_numba(
        x + 0.5 * dt * k2,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    k4 = F_vec_numba(
        x + dt * k3,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    x_new = x + (
        dt / 6.0
    ) * (
        k1
        + 2.0 * k2
        + 2.0 * k3
        + k4
    )

    x_new[2] = wrap_phase_numba(x_new[2])

    return x_new


@njit(cache=True)
def rk4_step_combined(
    y,
    dt,
    p,
    eta_R,
    eta_I,
    J_R_value,
    J_I_value,
):
    k1 = combined_rhs_numba(
        y,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    k2 = combined_rhs_numba(
        y + 0.5 * dt * k1,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    k3 = combined_rhs_numba(
        y + 0.5 * dt * k2,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    k4 = combined_rhs_numba(
        y + dt * k3,
        p,
        eta_R,
        eta_I,
        J_R_value,
        J_I_value,
    )

    y_new = y + (
        dt / 6.0
    ) * (
        k1
        + 2.0 * k2
        + 2.0 * k3
        + k4
    )

    y_new[2] = wrap_phase_numba(y_new[2])

    return y_new


# ============================================================
# 8. Numba integration blocks
# ============================================================

@njit(cache=True)
def integrate_background_steps(
    x,
    n_steps,
    dt,
    p,
    eta_R,
    eta_I,
    J_R_value,
    J_I_value,
):
    current_x = x.copy()

    for _ in range(n_steps):
        current_x = rk4_step_background(
            current_x,
            dt,
            p,
            eta_R,
            eta_I,
            J_R_value,
            J_I_value,
        )

    return current_x


@njit(cache=True)
def integrate_combined_steps(
    y,
    n_steps,
    dt,
    p,
    eta_R,
    eta_I,
    J_R_value,
    J_I_value,
):
    current_y = y.copy()

    for _ in range(n_steps):
        current_y = rk4_step_combined(
            current_y,
            dt,
            p,
            eta_R,
            eta_I,
            J_R_value,
            J_I_value,
        )

    return current_y


# ============================================================
# 9. Numba warm-up
# ============================================================

def warm_up_numba():
    print("Compiling Numba functions...", flush=True)

    test_x = np.array(
        [0.1, 0.1, 0.2 * np.pi],
        dtype=np.float64,
    )

    test_y = np.concatenate([
        test_x,
        np.eye(3, dtype=np.float64).ravel(),
    ])

    _ = integrate_background_steps(
        test_x,
        1,
        1.0e-6,
        P,
        ETA_R,
        float(ETA_I_VALUES[0]),
        J_R,
        J_I,
    )

    _ = integrate_combined_steps(
        test_y,
        1,
        1.0e-6,
        P,
        ETA_R,
        float(ETA_I_VALUES[0]),
        J_R,
        J_I,
    )

    print("Numba compilation finished.", flush=True)


# ============================================================
# 10. Lyapunov spectrum
# ============================================================

def lyapunov_spectrum_fast(
    x0,
    p,
    eta_R,
    eta_I,
    J_R_value,
    J_I_value,
    t_transient=T_TRANSIENT,
    t_accumulation=T_ACCUMULATION,
    dt=DT,
    qr_interval=QR_INTERVAL,
    show_progress=SHOW_PROGRESS,
):
    if t_transient < 0.0:
        raise ValueError(
            "t_transient cannot be negative."
        )

    if t_accumulation <= 0.0:
        raise ValueError(
            "t_accumulation must be positive."
        )

    if dt <= 0.0:
        raise ValueError(
            "dt must be positive."
        )

    if qr_interval < dt:
        raise ValueError(
            "qr_interval must be greater than or equal to dt."
        )

    steps_per_qr = int(round(qr_interval / dt))

    if not np.isclose(
        steps_per_qr * dt,
        qr_interval,
        rtol=1.0e-12,
        atol=1.0e-14,
    ):
        raise ValueError(
            "qr_interval must be an integer multiple of dt."
        )

    x = np.asarray(
        x0,
        dtype=np.float64,
    ).copy()

    if x.shape != (3,):
        raise ValueError(
            "x0 must contain exactly three values."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "x0 contains non-finite values."
        )

    calculation_start = time.perf_counter()

    # --------------------------------------------------------
    # Remove transient
    # --------------------------------------------------------

    n_transient_steps = int(
        round(t_transient / dt)
    )

    if show_progress:
        print(
            f"  Removing transient: "
            f"T={t_transient:g}, "
            f"steps={n_transient_steps:,}",
            flush=True,
        )

    if n_transient_steps > 0:
        x = integrate_background_steps(
            x,
            n_transient_steps,
            dt,
            p,
            eta_R,
            eta_I,
            J_R_value,
            J_I_value,
        )

    if not np.all(np.isfinite(x)):
        raise FloatingPointError(
            "Transient integration produced "
            "non-finite values."
        )

    if (
        abs(x[0]) < AMPLITUDE_EPS
        or abs(x[1]) < AMPLITUDE_EPS
    ):
        raise FloatingPointError(
            "Amplitude became too close to zero "
            "after transient."
        )

    if show_progress:
        print(
            "  Transient removed. "
            f"State = [{x[0]:.6e}, "
            f"{x[1]:.6e}, "
            f"{x[2]:.6e}]",
            flush=True,
        )

    # --------------------------------------------------------
    # Initialize tangent matrix
    # --------------------------------------------------------

    y = np.concatenate([
        x,
        np.eye(3, dtype=np.float64).ravel(),
    ])

    log_sum = np.zeros(
        3,
        dtype=np.float64,
    )

    n_total_steps = int(
        round(t_accumulation / dt)
    )

    n_full_blocks = (
        n_total_steps // steps_per_qr
    )

    remainder_steps = (
        n_total_steps % steps_per_qr
    )

    n_blocks = n_full_blocks

    if remainder_steps > 0:
        n_blocks += 1

    if n_blocks <= 0:
        raise ValueError(
            "Accumulation interval is too short."
        )

    history = np.empty(
        (n_blocks, 4),
        dtype=np.float64,
    )

    elapsed = 0.0
    progress_every = max(
        1,
        n_blocks // 10,
    )

    if show_progress:
        print(
            f"  Accumulating spectrum: "
            f"T={t_accumulation:g}, "
            f"RK4 steps={n_total_steps:,}, "
            f"QR blocks={n_blocks:,}",
            flush=True,
        )

    # --------------------------------------------------------
    # Background + tangent integration
    # --------------------------------------------------------

    for block_index in range(n_blocks):
        if block_index < n_full_blocks:
            current_block_steps = steps_per_qr
        else:
            current_block_steps = remainder_steps

        y = integrate_combined_steps(
            y,
            current_block_steps,
            dt,
            p,
            eta_R,
            eta_I,
            J_R_value,
            J_I_value,
        )

        if not np.all(np.isfinite(y)):
            raise FloatingPointError(
                "Background/tangent integration "
                "produced non-finite values."
            )

        Q_raw = y[3:].reshape((3, 3))
        Q, R = np.linalg.qr(Q_raw)

        diagonal = np.abs(np.diag(R))

        if not np.all(np.isfinite(diagonal)):
            raise FloatingPointError(
                "QR decomposition produced "
                "non-finite values."
            )

        if np.any(diagonal <= QR_DIAGONAL_EPS):
            print(
                "\n  QR failure diagnostics:",
                flush=True,
            )
            print(
                f"    block = {block_index + 1}",
                flush=True,
            )
            print(
                f"    state = {y[:3]}",
                flush=True,
            )
            print(
                f"    abs(diag(R)) = {diagonal}",
                flush=True,
            )

            raise FloatingPointError(
                "The tangent matrix lost numerical rank. "
                "Try reducing DT or QR_INTERVAL."
            )

        log_sum += np.log(diagonal)

        # 使用正交化后的 Q 替换切向矩阵
        y[3:] = Q.ravel()

        block_duration = (
            current_block_steps * dt
        )

        elapsed += block_duration

        current_spectrum = np.sort(
            log_sum / elapsed
        )[::-1]

        history[block_index, 0] = elapsed
        history[block_index, 1:] = current_spectrum

        if show_progress:
            should_print = (
                (block_index + 1)
                % progress_every == 0
                or block_index == n_blocks - 1
            )

            if should_print:
                percent = (
                    100.0
                    * (block_index + 1)
                    / n_blocks
                )

                print(
                    f"  {percent:5.1f}% | "
                    f"kappa_0 t / hbar="
                    f"{elapsed:9.2f} | "
                    f"lambda_max="
                    f"{current_spectrum[0]: .8e}",
                    flush=True,
                )

    final_spectrum = np.sort(
        log_sum / elapsed
    )[::-1]

    final_state = y[:3].copy()
    final_state[2] = (
        (final_state[2] + np.pi)
        % (2.0 * np.pi)
        - np.pi
    )

    run_time = (
        time.perf_counter()
        - calculation_start
    )

    if show_progress:
        print(
            f"  Point finished in "
            f"{run_time:.2f} seconds.",
            flush=True,
        )

    return (
        final_spectrum,
        history,
        final_state,
        run_time,
    )


# ============================================================
# 11. Save summary results
# ============================================================

def save_results(results, output_dir):
    fields = [
        "point_index",
        "p",
        "eta_R",
        "eta_I",
        "J_R",
        "J_I",
        "ratio",
        "log10_ratio",
        "t_transient",
        "t_accumulation",
        "dt",
        "qr_interval",
        "lambda_max",
        "lambda_2",
        "lambda_3",
        "calculation_seconds",
    ]

    filename = (
        output_dir
        / "lyapunov_results.csv"
    )

    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(results)


# ============================================================
# 12. Plot parameter scan
# ============================================================

def plot_scan(results, output_dir):
    selected = sorted(
        results,
        key=lambda row: row["log10_ratio"],
    )

    xs = np.array(
        [
            row["log10_ratio"]
            for row in selected
        ],
        dtype=float,
    )

    lambda_1 = np.array(
        [
            row["lambda_max"]
            for row in selected
        ],
        dtype=float,
    )

    lambda_2 = np.array(
        [
            row["lambda_2"]
            for row in selected
        ],
        dtype=float,
    )

    lambda_3 = np.array(
        [
            row["lambda_3"]
            for row in selected
        ],
        dtype=float,
    )

    # 公共标题
    #
    # 显示为：
    # eta_R = 3 × 10^{-4}
    # kappa_0 t / hbar = 5000
    figure_title = (
        rf"$p={P:g},\quad "
        rf"\eta_R=3\times10^{{-4}},\quad "
        rf"J_R={J_R:g},\quad "
        rf"J_I={J_I:g},\quad "
        rf"(\kappa_0 t)"
        rf"={T_ACCUMULATION:g}$"
    )

    # --------------------------------------------------------
    # Maximum Lyapunov exponent
    # --------------------------------------------------------

    fig1, ax1 = plt.subplots(
        figsize=(9, 6)
    )

    ax1.plot(
        xs,
        lambda_1,
        color="red",
        linestyle="-",
        marker="o",
        markersize=7,
        markerfacecolor="none",
        markeredgewidth=1.6,
        label=r"$\lambda_{\max}$",
    )

    ax1.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )

    ax1.set_xlabel(
        r"$\log_{10}(\eta_R/\eta_I)$"
    )

    ax1.set_ylabel(
        r"$\lambda_{\max}$"
    )

    ax1.set_title(figure_title)

    style_axis(ax1)

    ax1.legend(
        fontsize=13,
        frameon=True,
    )

    fig1.tight_layout()

    fig1.savefig(
        output_dir / "lyapunov_scan.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig1.savefig(
        output_dir / "lyapunov_scan.pdf",
        bbox_inches="tight",
    )

    # --------------------------------------------------------
    # Full Lyapunov spectrum
    # --------------------------------------------------------

    fig2, ax2 = plt.subplots(
        figsize=(9, 6)
    )

    ax2.plot(
        xs,
        lambda_1,
        color="red",
        marker="o",
        markersize=6,
        markerfacecolor="none",
        label=r"$\lambda_1$",
    )

    ax2.plot(
        xs,
        lambda_2,
        color="blue",
        marker="s",
        markersize=6,
        markerfacecolor="none",
        label=r"$\lambda_2$",
    )

    ax2.plot(
        xs,
        lambda_3,
        color="green",
        marker="^",
        markersize=6,
        markerfacecolor="none",
        label=r"$\lambda_3$",
    )

    ax2.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )

    ax2.set_xlabel(
        r"$\log_{10}(\eta_R/\eta_I)$"
    )

    ax2.set_ylabel(
        "Lyapunov exponents"
    )

    ax2.set_title(figure_title)

    style_axis(ax2)

    ax2.legend(
        fontsize=13,
        frameon=True,
    )

    fig2.tight_layout()

    fig2.savefig(
        output_dir
        / "lyapunov_full_spectrum.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig2.savefig(
        output_dir
        / "lyapunov_full_spectrum.pdf",
        bbox_inches="tight",
    )

    print(
        "\nCalculation finished. "
        "Close the plot windows to exit.",
        flush=True,
    )

    plt.show(block=True)


# ============================================================
# 13. Plot convergence histories
# ============================================================

def plot_convergence_histories(
    all_histories,
    output_dir,
):
    """
    将所有参数点的 lambda_max 收敛过程画在同一张图中。
    """
    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    colors = plt.cm.viridis(
        np.linspace(
            0.0,
            1.0,
            len(all_histories),
        )
    )

    for color, item in zip(
        colors,
        all_histories,
    ):
        history = item["history"]
        ratio = item["ratio"]

        ax.plot(
            history[:, 0],
            history[:, 1],
            color=color,
            linewidth=1.4,
            label=(
                rf"$\eta_R/\eta_I"
                rf"={ratio:.1f}$"
            ),
        )

    ax.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )

    # 修改后的横坐标
    ax.set_xlabel(
        r"$\kappa_0 t/\hbar$"
    )

    ax.set_ylabel(
        r"$\lambda_{\max}(t)$"
    )

    ax.set_title(
        rf"Convergence of the maximum Lyapunov exponent"
        "\n"
        rf"$\eta_R=3\times10^{{-4}}$"
    )

    style_axis(ax)

    ax.legend(
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0.0,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "lyapunov_convergence.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir
        / "lyapunov_convergence.pdf",
        bbox_inches="tight",
    )


# ============================================================
# 14. Save run settings
# ============================================================

def save_settings(output_dir):
    settings_file = (
        output_dir
        / "run_settings.txt"
    )

    with open(
        settings_file,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(f"P = {P!r}\n")
        file.write(f"J_R = {J_R!r}\n")
        file.write(f"J_I = {J_I!r}\n")
        file.write(f"ETA_R = {ETA_R!r}\n")
        file.write(
            "ETA_R_LATEX = "
            r"3\times10^{-4}"
            "\n"
        )

        file.write(
            f"N_ETA_I = {N_ETA_I!r}\n"
        )

        file.write(
            "ETA_I_VALUES = "
            + np.array2string(
                ETA_I_VALUES,
                precision=17,
                separator=", ",
            )
            + "\n"
        )

        file.write(
            "X0 = "
            + np.array2string(
                X0,
                precision=17,
                separator=", ",
            )
            + "\n"
        )

        file.write(
            f"T_TRANSIENT = "
            f"{T_TRANSIENT!r}\n"
        )

        file.write(
            f"T_ACCUMULATION = "
            f"{T_ACCUMULATION!r}\n"
        )

        file.write(
            "TIME_AXIS_LABEL = "
            "kappa_0 t / hbar\n"
        )

        file.write(f"DT = {DT!r}\n")

        file.write(
            f"QR_INTERVAL = "
            f"{QR_INTERVAL!r}\n"
        )

        file.write(
            "USE_PARAMETER_CONTINUATION = "
            f"{USE_PARAMETER_CONTINUATION!r}\n"
        )

        file.write(
            "CONTINUATION_TRANSIENT = "
            f"{CONTINUATION_TRANSIENT!r}\n"
        )


# ============================================================
# 15. Main parameter scan
# ============================================================

def main():
    validate_settings()

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        BASE_DIR
        / f"lyapunov_p{P:g}_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    save_settings(output_dir)

    print("=" * 65)
    print("Fast Lyapunov spectrum scan")
    print("=" * 65)

    print(f"P                  = {P}")
    print(f"ETA_R              = {ETA_R:.10e}")
    print(f"J_R                 = {J_R}")
    print(f"J_I                 = {J_I}")
    print(
        f"number of points    = "
        f"{len(ETA_I_VALUES)}"
    )
    print(
        f"transient time      = "
        f"{T_TRANSIENT}"
    )
    print(
        f"accumulation time   = "
        f"{T_ACCUMULATION}"
    )
    print(f"RK4 dt              = {DT}")
    print(
        f"QR interval         = "
        f"{QR_INTERVAL}"
    )
    print(
        f"RK4 steps per QR    = "
        f"{int(round(QR_INTERVAL / DT))}"
    )
    print(
        f"parameter continuation = "
        f"{USE_PARAMETER_CONTINUATION}"
    )

    print(
        f"\nResults directory:\n"
        f"{output_dir}\n"
    )

    warm_up_numba()

    results = []
    all_histories = []

    n_points = len(ETA_I_VALUES)
    current_x0 = X0.copy()

    total_start = time.perf_counter()

    for point_index, eta_I_value in enumerate(
        ETA_I_VALUES,
        start=1,
    ):
        eta_I = float(eta_I_value)
        eta_R = float(ETA_R)

        ratio = eta_R / eta_I
        log10_ratio = np.log10(ratio)

        # 选择初态和暂态时间
        if (
            USE_PARAMETER_CONTINUATION
            and point_index > 1
        ):
            point_x0 = current_x0.copy()
            point_transient = (
                CONTINUATION_TRANSIENT
            )
        else:
            point_x0 = X0.copy()
            point_transient = T_TRANSIENT

        print("\n" + "=" * 65)

        print(
            f"[{point_index}/{n_points}] "
            f"eta_I={eta_I:.10e}"
        )

        print(
            f"eta_R/eta_I={ratio:.10g}, "
            f"log10(ratio)="
            f"{log10_ratio:.10g}"
        )

        print(
            f"Transient used: "
            f"{point_transient:g}"
        )

        try:
            (
                spectrum,
                history,
                final_state,
                run_time,
            ) = lyapunov_spectrum_fast(
                x0=point_x0,
                p=P,
                eta_R=eta_R,
                eta_I=eta_I,
                J_R_value=J_R,
                J_I_value=J_I,
                t_transient=point_transient,
                t_accumulation=T_ACCUMULATION,
                dt=DT,
                qr_interval=QR_INTERVAL,
                show_progress=SHOW_PROGRESS,
            )

        except Exception as error:
            print(
                f"\nParameter point "
                f"{point_index} failed:",
                flush=True,
            )

            print(
                f"{type(error).__name__}: "
                f"{error}",
                flush=True,
            )

            print(
                "Completed parameter points "
                "are retained in the output directory.",
                flush=True,
            )

            raise

        print(
            "\n  Final spectrum:"
            f"\n    lambda_1 = "
            f"{spectrum[0]: .12e}"
            f"\n    lambda_2 = "
            f"{spectrum[1]: .12e}"
            f"\n    lambda_3 = "
            f"{spectrum[2]: .12e}",
            flush=True,
        )

        current_x0 = final_state.copy()

        # ----------------------------------------------------
        # Save full history
        # ----------------------------------------------------

        if SAVE_HISTORY:
            history_filename = (
                f"point_{point_index:04d}_"
                f"etaR_{eta_R:.10e}_"
                f"etaI_{eta_I:.10e}.npz"
            )

            np.savez_compressed(
                output_dir / history_filename,

                # Columns:
                # kappa_0 t / hbar,
                # lambda_1,
                # lambda_2,
                # lambda_3
                history=history,

                history_columns=np.array([
                    "kappa_0_t_over_hbar",
                    "lambda_1",
                    "lambda_2",
                    "lambda_3",
                ]),

                final_spectrum=spectrum,
                final_state=final_state,
                initial_state=point_x0,

                p=P,
                eta_R=eta_R,
                eta_I=eta_I,
                J_R=J_R,
                J_I=J_I,

                ratio=ratio,
                log10_ratio=log10_ratio,

                t_transient=point_transient,
                t_accumulation=T_ACCUMULATION,

                dt=DT,
                qr_interval=QR_INTERVAL,

                calculation_seconds=run_time,
            )

        result_row = {
            "point_index": point_index,
            "p": P,
            "eta_R": eta_R,
            "eta_I": eta_I,
            "J_R": J_R,
            "J_I": J_I,
            "ratio": ratio,
            "log10_ratio": log10_ratio,
            "t_transient": point_transient,
            "t_accumulation": T_ACCUMULATION,
            "dt": DT,
            "qr_interval": QR_INTERVAL,
            "lambda_max": spectrum[0],
            "lambda_2": spectrum[1],
            "lambda_3": spectrum[2],
            "calculation_seconds": run_time,
        }

        results.append(result_row)

        all_histories.append({
            "point_index": point_index,
            "eta_I": eta_I,
            "ratio": ratio,
            "history": history,
        })

        # 每完成一个参数点立即保存
        save_results(
            results,
            output_dir,
        )

    total_time = (
        time.perf_counter()
        - total_start
    )

    print("\n" + "=" * 65)
    print("All parameter points completed.")

    print(
        f"Total calculation time: "
        f"{total_time:.2f} seconds"
    )

    print(
        f"Average per point: "
        f"{total_time / n_points:.2f} seconds"
    )

    print(
        f"\nResults saved to:\n"
        f"{output_dir}"
    )

    print("=" * 65)

    # 画 Lyapunov 指数收敛图
    plot_convergence_histories(
        all_histories,
        output_dir,
    )

    # 画参数扫描图
    plot_scan(
        results,
        output_dir,
    )


# ============================================================
# 16. Run
# ============================================================

if __name__ == "__main__":
    main()
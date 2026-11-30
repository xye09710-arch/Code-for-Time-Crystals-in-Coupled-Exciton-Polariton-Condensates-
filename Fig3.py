import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches

# =========================
#  1. 定义解析部分的函数 (Left Plot)
# =========================
def ineq_region(alpha, G, B):
    ineq1 = (B < 3.0 * G)
    ineq2 = (B * G + 2.0 * G**2 + 1.0 - alpha * (G + B) < 0)
    return ineq1 & ineq2

def kappa_I(alpha, gamma):
    denom = 2.0 * (gamma * alpha + 1.0)
    return (1.0 + gamma**2) / denom

def SI(alpha, beta, gamma):
    kI = kappa_I(alpha, gamma).astype(np.complex128)
    A = gamma**2 * (1.0 - 8.0 * kI) + (1.0 - 2.0 * kI) ** 2
    B = gamma**2 * (1.0 - 4.0 * kI) + (1.0 - 2.0 * kI) ** 2
    disc = (
        A**2 - 16.0 * kI * gamma**2 * (1.0 + 1.0 / (beta**2)) *
        (4.0 * kI**2 * gamma**2 - (1.0 - 2.0 * kI) ** 2 * (1.0 + gamma**2))
    )
    return (A + np.sqrt(disc)) / (2.0 * B)

def _P2_P3_new(alpha, beta, gamma):
    beta = beta.astype(np.complex128)
    gamma = gamma.astype(np.complex128)
    alpha = np.complex128(alpha)
    kI = kappa_I(alpha, gamma).astype(np.complex128)
    si = SI(alpha, beta, gamma)

    P2 = (-4 * beta**2 + 2 * si * beta**2 - 7 * si**2 * beta**2 + 3 * si**2 * alpha**2 * beta**2
          + 6 * si * alpha * beta**2 * gamma - 6 * si**2 * alpha * beta**2 * gamma
          + 12 * beta**2 * gamma**2 - 24 * si * beta**2 * gamma**2 + 12 * si**2 * beta**2 * gamma**2
          - 24 * si * beta**2 * kI + 24 * si**2 * beta**2 * kI + 12 * si * alpha**2 * beta**2 * kI
          - 12 * si**2 * alpha**2 * beta**2 * kI)

    P3 = (-16 * beta**3 + 12 * si * beta**3 - 30 * si**2 * beta**3 - 20 * si**3 * beta**3
          + 18 * si**2 * alpha**2 * beta**3 - 72 * si**3 * alpha**2 * beta**3
          - 72 * si * alpha * beta**3 * gamma - 72 * si**2 * alpha * beta**3 * gamma
          + 144 * si**3 * alpha * beta**3 * gamma - 144 * beta**3 * gamma**2
          + 324 * si * beta**3 * gamma**2 - 216 * si**2 * beta**3 * gamma**2
          + 36 * si**3 * beta**3 * gamma**2 - 144 * si * beta**3 * kI
          + 72 * si**2 * beta**3 * kI + 72 * si**3 * beta**3 * kI
          + 72 * si * alpha**2 * beta**3 * kI - 360 * si**2 * alpha**2 * beta**3 * kI
          + 288 * si**3 * alpha**2 * beta**3 * kI - 648 * si * alpha * beta**3 * gamma * kI
          + 1296 * si**2 * alpha * beta**3 * gamma * kI - 648 * si**3 * alpha * beta**3 * gamma * kI)
    return si, P2, P3

def lambda1(alpha, beta, gamma):
    si, P2, P3 = _P2_P3_new(alpha, beta, gamma)
    big_sqrt = np.sqrt(4.0 * (P2**3) + (P3**2))
    C = (P3 + big_sqrt) ** (1.0 / 3.0)
    return -(4.0 / 3.0) * (-beta + si * beta) - (2.0 ** (1.0 / 3.0) * P2) / (3.0 * C) + (1.0 / (3.0 * 2.0 ** (1.0 / 3.0))) * C

def lambda2(alpha, beta, gamma):
    si, P2, P3 = _P2_P3_new(alpha, beta, gamma)
    big_sqrt = np.sqrt(4.0 * (P2**3) + (P3**2))
    C = (P3 + big_sqrt) ** (1.0 / 3.0)
    i = 1j
    return -(4.0 / 3.0) * (-beta + si * beta) + ((1.0 + i * np.sqrt(3.0)) * P2) / (3.0 * (2.0 ** (2.0 / 3.0)) * C) - (1.0 / (6.0 * (2.0 ** (1.0 / 3.0)))) * (1.0 - i * np.sqrt(3.0)) * C

def lambda3(alpha, beta, gamma):
    si, P2, P3 = _P2_P3_new(alpha, beta, gamma)
    big_sqrt = np.sqrt(4.0 * (P2**3) + (P3**2))
    C = (P3 + big_sqrt) ** (1.0 / 3.0)
    i = 1j
    return -(4.0 / 3.0) * (-beta + si * beta) + ((1.0 - i * np.sqrt(3.0)) * P2) / (3.0 * (2.0 ** (2.0 / 3.0)) * C) - (1.0 / (6.0 * (2.0 ** (1.0 / 3.0)))) * (1.0 + i * np.sqrt(3.0)) * C

# =========================
#  2. ODE 系统定义
# =========================
def system(t, y, p, J_R, J_I, eta_R, eta_I):
    R1, R2, phi = y
    eps = 1e-8
    R1 = max(R1, eps)
    R2 = max(R2, eps)

    dR1dt = R1 * (p - eta_I * R1**2) + R2 * (J_I * np.cos(phi) - J_R * np.sin(phi))
    dR2dt = R2 * (p - eta_I * R2**2) + R1 * (J_I * np.cos(phi) + J_R * np.sin(phi))
    dphidt = -eta_R * (R1**2 - R2**2) - J_R * (R2/R1 - R1/R2) * np.cos(phi) - J_I * (R2/R1 + R1/R2) * np.sin(phi)

    return [dR1dt, dR2dt, dphidt]

# =========================
#  统一的样式设置函数
# =========================
def apply_unified_style(ax, xlabel, ylabel, title=""):
    # 大幅增大字体和线宽，确保缩放后清晰
    ax.set_xlabel(xlabel, fontsize=30)
    ax.set_ylabel(ylabel, fontsize=30)
    if title:
        ax.set_title(title, fontsize=26)
    ax.tick_params(axis='both', labelsize=26, width=2.5, length=8)
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)
    ax.grid(True, ls="--", linewidth=1.5, alpha=0.6)

# =========================
#  3. 主函数：拼图与运行
# =========================
def main():
    alpha_input = 3.0  
    print(f"当前使用的 alpha = {alpha_input}")

    fig = plt.figure(figsize=(16, 9), dpi=150)
    # 稍微增加了 hspace 以避免上下两图标签重叠
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.2, 1], wspace=0.18, hspace=0.32)

    # --------------------------------------------------
    # 【左图】等高线区域图
    # --------------------------------------------------
    print("-> 正在计算并绘制左图 (Region Plot)...")
    ax1 = fig.add_subplot(gs[:, 0])
    n_grid = 500
    g = np.linspace(0.0, 3.0, n_grid)
    b = np.linspace(0.2, 8.0, n_grid)
    G, B = np.meshgrid(g, b)

    region_ineq = ineq_region(alpha_input, G, B)

    def pos_region(lam):
        re = np.real(lam)
        invalid = ~np.isfinite(re) | ~np.isfinite(np.imag(lam))
        re = np.ma.array(re, mask=invalid)
        return (np.round(re, decimals=5) > 0)

    Bc, Gc = B.astype(np.complex128), G.astype(np.complex128)
    union_pos = (pos_region(lambda1(alpha_input, Bc, Gc)) |
                 pos_region(lambda2(alpha_input, Bc, Gc)) |
                 pos_region(lambda3(alpha_input, Bc, Gc)))
    
    final_region = region_ineq & union_pos
    
    ax1.contourf(G, B, final_region.astype(float), levels=[0.5, 1.5], colors=[(0.196, 0.804, 0.196, 0.50)])
    ax1.plot(g, 3.0*g, color="black", lw=3)
    F = B*G + 2*G**2 + 1 - alpha_input*(G+B)
    ax1.contour(G, B, F, levels=[0], colors=["blue"], linewidths=3)

    try:
        lam1_re = np.ma.array(np.real(lambda1(alpha_input, Bc, Gc)), mask=~np.isfinite(np.real(lambda1(alpha_input, Bc, Gc))))
        lam2_re = np.ma.array(np.real(lambda2(alpha_input, Bc, Gc)), mask=~np.isfinite(np.real(lambda2(alpha_input, Bc, Gc))))
        lam3_re = np.ma.array(np.real(lambda3(alpha_input, Bc, Gc)), mask=~np.isfinite(np.real(lambda3(alpha_input, Bc, Gc))))
        ax1.contour(G, B, lam1_re, levels=[0], colors="red", linewidths=3)
        ax1.contour(G, B, lam2_re, levels=[0], colors="red", linewidths=3)
        ax1.contour(G, B, lam3_re, levels=[0], colors="red", linewidths=3)
    except:
        pass

    ax1.set_xlim(0.0, 3.0)
    ax1.set_ylim(0.2, 8.0)
    
    apply_unified_style(ax1, r"$\gamma$", r"$\beta$", "")
    
    # 放大左上角文本
    ax1.text(0.05, 0.95, r'$\alpha=3$', transform=ax1.transAxes, fontsize=36, verticalalignment='top')
    
    # 画标记点
    ax1.scatter([1], [2], marker='^', s=200, color='purple', zorder=5)
    circle_coords = [(0.665, 2), (1.849, 2), (1, 0.67), (1, 3.0)]
    for (xc, yc) in circle_coords:
        ax1.scatter([xc], [yc], marker='o', s=200, color='purple', zorder=5)

    # 画双向箭头
    ax1.annotate('', xy=(1, 4.03), xytext=(1, 0.22), 
                 arrowprops=dict(arrowstyle='<->', color='purple', lw=3), zorder=4)
    ax1.plot([0.97, 1.03], [0.25, 0.25], color='purple', lw=3)
    ax1.plot([0.97, 1.03], [4, 4], color='purple', lw=3)

    ax1.annotate('', xy=(2.02, 2), xytext=(0.48, 2), 
                 arrowprops=dict(arrowstyle='<->', color='purple', lw=3), zorder=4)
    ax1.plot([0.5, 0.5], [1.9, 2.1], color='purple', lw=3)
    ax1.plot([2, 2], [1.9, 2.1], color='purple', lw=3)

    # 放大子图编号
    ax1.text(-0.06, 1.00, "(a)", transform=ax1.transAxes, fontsize=30, va='top', ha='right')


    # ========================== 公共 ODE 参数 ==========================
    t_span = (0, 20)
    t_eval = np.linspace(0, 20, 1000)
    N = 100
    eta_R = 3.0 / N**2
    eta_I = 1.0 / N**2


    # --------------------------------------------------
    # 【右上图】固定 p=20.0，扫描 J_I
    # --------------------------------------------------
    print("\n-> 正在计算右上图: 扫描 J_I...")
    ax2 = fig.add_subplot(gs[0, 1])
    
    p_fixed = 20.0
    J_R_fixed = 10.0
    # 点数减少为约 2/3 (原 200 -> 134)
    J_I_values = np.linspace(5.0, 20.0, 134)
    
    R1_sq_bif_top = []
    R2_sq_bif_top = []
    J_I_record = []
    y0_top = [10**-3, 10**-3, 0.2 * np.pi]

    for count, J_I in enumerate(J_I_values):
        if count % 20 == 0:
            print(f"   Top Right Progress: J_I = {J_I:.3f} ({count}/134)")
            
        sol = solve_ivp(system, t_span, y0_top, args=(p_fixed, J_R_fixed, J_I, eta_R, eta_I),
                        t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-8)
        if sol.success:
            R1_last = sol.y[0][-100:]
            R2_last = sol.y[1][-100:]
            R1_sq_bif_top.extend(R1_last ** 2)
            R2_sq_bif_top.extend(R2_last ** 2)
            J_I_record.extend([J_I / J_R_fixed] * len(R1_last))
            y0_top = sol.y[:, -1]

    # 点缩小 s=1
    ax2.scatter(J_I_record, R1_sq_bif_top, s=1, c='blue', alpha=0.6, label=r'$N_1$')
    ax2.scatter(J_I_record, R2_sq_bif_top, s=1, c='red', alpha=0.6, label=r'$N_2$')
    
    apply_unified_style(ax2, r'$\gamma$', r'$N_i$', "")
    # 单独调小右上图的 gamma 横坐标大小以防止重叠
    ax2.set_xlabel(r'$\gamma$', fontsize=23)
    
    # 图例字体大幅放大
    ax2.legend(fontsize=21, loc='upper left', frameon=True)
    ax2.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
    ax2.ticklabel_format(axis='both', style='sci', scilimits=(0,0))
    # 极大幅度放大科学计数法
    ax2.yaxis.get_offset_text().set_fontsize(24)
    
    # 放大的子图编号
    ax2.text(-0.09, 1.00, "(b)", transform=ax2.transAxes, fontsize=30, va='top', ha='right')


    # --------------------------------------------------
    # 【右下图】固定 J_R=10.0, J_I=10.0，扫描 p
    # --------------------------------------------------
    print("\n-> 正在计算右下图: 扫描 p...")
    ax3 = fig.add_subplot(gs[1, 1])
    
    J_R_bot = 10.0
    J_I_bot = 10.0
    # 点数减少为约 2/3 (原 200 -> 134)
    p_values = np.linspace(2.0, 40.0, 134)

    R1_sq_bif_bot = []
    R2_sq_bif_bot = []
    p_record = []
    y0_bot = [10**-3, 10**-3, 0.2 * np.pi]

    for count, p_val in enumerate(p_values):
        if count % 20 == 0:
            print(f"   Bottom Right Progress: p = {p_val:.3f} ({count}/134)")
            
        sol = solve_ivp(system, t_span, y0_bot, args=(p_val, J_R_bot, J_I_bot, eta_R, eta_I),
                        t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-8)
        if sol.success:
            R1_last = sol.y[0][-100:]
            R2_last = sol.y[1][-100:]
            R1_sq_bif_bot.extend(R1_last ** 2)
            R2_sq_bif_bot.extend(R2_last ** 2)
            p_record.extend([p_val / J_R_bot] * len(R1_last))
            y0_bot = sol.y[:, -1]

    # 点缩小 s=1
    ax3.scatter(p_record, R1_sq_bif_bot, s=1, c='blue', alpha=0.6, label=r'$N_1$')
    ax3.scatter(p_record, R2_sq_bif_bot, s=1, c='red', alpha=0.6, label=r'$N_2$')
    
    apply_unified_style(ax3, r'$\beta$', r'$N_i$', "")
    # 图例字体大幅放大
    ax3.legend(fontsize=21, loc='upper left', frameon=True)
    ax3.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
    ax3.ticklabel_format(axis='both', style='sci', scilimits=(0,0))
    # 极大幅度放大科学计数法
    ax3.yaxis.get_offset_text().set_fontsize(24)

    # 放大的子图编号
    ax3.text(-0.09, 1.00, "(c)", transform=ax3.transAxes, fontsize=30, va='top', ha='right')

    print("\n-> 计算全部完成，正在显示图片！")
    
    # 调整四周留白以容纳更大字体
    plt.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.12)
    
    plt.show()

if __name__ == "__main__":
    main()
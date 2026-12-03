
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.signal import find_peaks
from pathlib import Path
import sys

# ============================================================
# 1. Original coupled background + covariance equations
# ============================================================

# Original phase-diagram functions
def ineq_region(alpha, G, B):
    return (B < 3.0 * G) & (B * G + 2.0 * G**2 + 1.0 - alpha * (G + B) < 0)

def kappa_I(alpha, gamma):
    return (1.0 + gamma**2) / (2.0 * (gamma * alpha + 1.0))

def SI(alpha, beta, gamma):
    kI = kappa_I(alpha, gamma).astype(np.complex128)
    A = gamma**2 * (1.0 - 8.0 * kI) + (1.0 - 2.0 * kI) ** 2
    B = gamma**2 * (1.0 - 4.0 * kI) + (1.0 - 2.0 * kI) ** 2
    disc = (A**2 - 16.0 * kI * gamma**2 * (1.0 + 1.0 / (beta**2)) *
            (4.0 * kI**2 * gamma**2 - (1.0 - 2.0 * kI) ** 2 * (1.0 + gamma**2)))
    return (A + np.sqrt(disc)) / (2.0 * B)

def lambda_all(alpha, beta, gamma):
    beta = beta.astype(np.complex128); gamma = gamma.astype(np.complex128); alpha = np.complex128(alpha)
    kI = kappa_I(alpha, gamma).astype(np.complex128); si = SI(alpha, beta, gamma)
    P2 = (-4*beta**2 + 2*si*beta**2 - 7*si**2*beta**2 + 3*si**2*alpha**2*beta**2 + 6*si*alpha*beta**2*gamma - 6*si**2*alpha*beta**2*gamma + 12*beta**2*gamma**2 - 24*si*beta**2*gamma**2 + 12*si**2*beta**2*gamma**2 - 24*si*beta**2*kI + 24*si**2*beta**2*kI + 12*si*alpha**2*beta**2*kI - 12*si**2*alpha**2*beta**2*kI)
    P3 = (-16*beta**3 + 12*si*beta**3 - 30*si**2*beta**3 - 20*si**3*beta**3 + 18*si**2*alpha**2*beta**3 - 72*si**3*alpha**2*beta**3 - 72*si*alpha*beta**3*gamma - 72*si**2*alpha*beta**3*gamma + 144*si**3*alpha*beta**3*gamma - 144*beta**3*gamma**2 + 324*si*beta**3*gamma**2 - 216*si**2*beta**3*gamma**2 + 36*si**3*beta**3*gamma**2 - 144*si*beta**3*kI + 72*si**2*beta**3*kI + 72*si**3*beta**3*kI + 72*si*alpha**2*beta**3*kI - 360*si**2*alpha**2*beta**3*kI + 288*si**3*alpha**2*beta**3*kI - 648*si*alpha*beta**3*gamma*kI + 1296*si**2*alpha*beta**3*gamma*kI - 648*si**3*alpha*beta**3*gamma*kI)
    big_sqrt = np.sqrt(4.0 * (P2**3) + (P3**2)); C = (P3 + big_sqrt) ** (1.0 / 3.0); term1 = -(4.0 / 3.0) * (-beta + si * beta)
    l1 = term1 - (2.0 ** (1.0 / 3.0) * P2) / (3.0 * C) + (1.0 / (3.0 * 2.0 ** (1.0 / 3.0))) * C
    i = 1j
    l2 = term1 + ((1.0 + i * np.sqrt(3.0)) * P2) / (3.0 * (2.0 ** (2.0 / 3.0)) * C) - (1.0 / (6.0 * (2.0 ** (1.0 / 3.0)))) * (1.0 - i * np.sqrt(3.0)) * C
    l3 = term1 + ((1.0 - i * np.sqrt(3.0)) * P2) / (3.0 * (2.0 ** (2.0 / 3.0)) * C) - (1.0 / (6.0 * (2.0 ** (1.0 / 3.0)))) * (1.0 + i * np.sqrt(3.0)) * C
    return l1, l2, l3

def coupled_system(t, y, p, eta_R, eta_I,
                   J_R, J_I, g, kappa,
                   J_Ig, J_Il, Delta):

    a1, a2 = y[0], y[1]
    Sigma = y[2:18].reshape((4, 4))

    abs_a1_sq = np.abs(a1)**2
    abs_a2_sq = np.abs(a2)**2

    # Background equations
    da1_dt = (
        (p - 1j*Delta)*a1
        - (eta_I + 1j*eta_R)*abs_a1_sq*a1
        + (J_I - 1j*J_R)*a2
    )

    da2_dt = (
        (p - 1j*Delta)*a2
        - (eta_I + 1j*eta_R)*abs_a2_sq*a2
        + (J_I - 1j*J_R)*a1
    )

    # Drift matrix A
    A_L = np.zeros((4, 4), dtype=complex)

    A_L[0,0] = (
        p + 1j*Delta
        + 2*(-eta_I + 1j*eta_R)*abs_a1_sq
    )

    A_L[0,1] = J_I + 1j*J_R
    A_L[0,2] = -(eta_I - 1j*eta_R)*np.conj(a1)**2

    A_L[1,0] = J_I + 1j*J_R

    A_L[1,1] = (
        p + 1j*Delta
        + 2*(-eta_I + 1j*eta_R)*abs_a2_sq
    )

    A_L[1,3] = -(eta_I - 1j*eta_R)*np.conj(a2)**2

    A_L[2,0] = -(eta_I + 1j*eta_R)*a1**2

    A_L[2,2] = (
        p - 1j*Delta
        + 2*(-eta_I - 1j*eta_R)*abs_a1_sq
    )

    A_L[2,3] = J_I - 1j*J_R

    A_L[3,1] = -(eta_I + 1j*eta_R)*a2**2
    A_L[3,2] = J_I - 1j*J_R

    A_L[3,3] = (
        p - 1j*Delta
        + 2*(-eta_I - 1j*eta_R)*abs_a2_sq
    )

    # Diffusion matrix D
    D = np.zeros((4, 4), dtype=complex)

    D[0,0] = D[1,1] = g + J_Ig
    D[0,1] = D[1,0] = J_Ig

    D[2,2] = kappa + J_Il + 4*eta_I*abs_a1_sq
    D[3,3] = kappa + J_Il + 4*eta_I*abs_a2_sq

    D[2,3] = D[3,2] = J_Il

    # Covariance equation
    dSigma_dt = (
        A_L @ Sigma
        + Sigma @ A_L.conj().T
        + D
    )

    return np.concatenate((
        [da1_dt, da2_dt],
        dSigma_dt.flatten()
    ))


# ============================================================
# 2. Base parameters and two scaled parameter sets
# ============================================================

base_params = {
    'Delta': 0.00,
    'eta_R': 3e-4,
    'eta_I': 1e-4,
    'J_R': 10,
    'J_I': 10,
    'g': 30,
    'kappa': 10,
    'J_Ig': 30,
    'J_Il': 10
}
base_params['p'] = (
    base_params['g'] - base_params['kappa']
    + base_params['J_Ig'] - base_params['J_Il']
) / 2.0

scaling_cases = {
    "Set A (C=1)": 1,
    "Set B (C=10)": 10
}
frequency_parameters = [
    'p', 'Delta', 'J_R', 'J_I', 'g', 'kappa', 'J_Ig', 'J_Il'
]

def make_scaled_params(base, C):
    par = base.copy()
    for key in frequency_parameters:
        par[key] *= C
    return par

def make_args(par):
    return (
        par['p'], par['eta_R'], par['eta_I'],
        par['J_R'], par['J_I'], par['g'], par['kappa'],
        par['J_Ig'], par['J_Il'], par['Delta']
    )

# ============================================================
# 3. Initial conditions
# ============================================================

alpha0_base = np.array([
    300.0,
    300.0*np.exp(1j*0.2*np.pi)
], dtype=complex)

# Vacuum initial condition for V_ij = <v_i^dagger v_j>.
# Use np.zeros((4, 4), dtype=complex) to reproduce the original zero-matrix calculation.
V0 = np.diag([0, 0, 1, 1]).astype(complex)
y0_base = np.concatenate([alpha0_base, V0.flatten()])

# ============================================================
# 4. Integration settings
# ============================================================

CHUNK_BASE = 20.0
MAX_TIME_BASE = 400.0  # Integrate through the full common-time interval.
DT_OUTPUT = 0.005

RTOL = 1e-10
ATOL = 1e-12
MAX_STEP_BASE = 0.02  # Resolve upward crossings; shorter than one tenth of a period.

def make_breakdown_events():
    """Upward crossings of R_i=1, detected by solve_ivp root finding."""
    def event_mode_1(t, y, *args):
        a = y[0]
        variance = np.real(y[2])  # V[0,0] in row-major flattening
        return variance / max(abs(a)**2, 1e-30) - 1.0

    def event_mode_2(t, y, *args):
        a = y[1]
        variance = np.real(y[7])  # V[1,1] in row-major flattening
        return variance / max(abs(a)**2, 1e-30) - 1.0

    for event in (event_mode_1, event_mode_2):
        event.terminal = False  # preserve the complete plotted trajectory
        event.direction = 1.0  # first upward reach of R_i = 1

    return (event_mode_1, event_mode_2)


# ============================================================
# 5. Independent integrations, continued in successive chunks
# ============================================================
OUTPUT_DIR = Path(__file__).resolve().parent
# Optional: reuse saved T400 data (only for unchanged physical parameters).
REUSE_SAVED_DATA = '--reuse-data' in sys.argv
print('Reusing saved T400 data.' if REUSE_SAVED_DATA else 'Running full T400 integration. Use --reuse-data to redraw from existing NPZ files.', flush=True)
if REUSE_SAVED_DATA:
    results = {}
    for label, C in scaling_cases.items():
        with np.load(OUTPUT_DIR/f'quantum_fluctuations_T400_C{C}.npz') as data:
            d = {k: data[k].copy() for k in data.files}
        d['C'] = C
        for key in ('t_break', 't_break_mapped'):
            d[key] = float(d[key]) if np.isfinite(d[key]) else None
        t_base = d['t_base']
        T_base = t_base[-1]
        if T_base != MAX_TIME_BASE:
            raise ValueError('Saved data do not cover the requested interval.')
        cycle_mid = d['cycle_mid']
        mask = d['valid_cycles']
        x, y = cycle_mid[mask], d['avg_dN1'][mask]
        if len(x) >= 3:
            slope, intercept = np.polyfit(x, y, 1)
            r2 = 1-np.sum((y-(slope*x+intercept))**2)/np.sum((y-y.mean())**2)
            d['fit'] = slope, intercept, r2
        results[label] = d
        print(f'Loaded C={C}: common breakdown time={d["t_break_mapped"]}; actual time={d["t_break"]}', flush=True)
else:
    results = {}
    for label, C in scaling_cases.items():
        par = make_scaled_params(base_params, C)
        y0 = np.concatenate([np.sqrt(C)*alpha0_base, V0.flatten()])
        results[label] = dict(C=C, params=par, last=y0,
                              parts=[y0[:, None]], events=[[], []])
        print(label, par, flush=True)

    start = 0.0
    grids = [np.array([0.0])]
    while start < MAX_TIME_BASE:
        end = min(start + CHUNK_BASE, MAX_TIME_BASE)
        grid = np.linspace(start, end, int(np.ceil((end-start)/DT_OUTPUT))+1)
        print(f'Integrating common time {start:g} -> {end:g}', flush=True)
        for label, d in results.items():
            C = d['C']
            sol = solve_ivp(coupled_system, (start/C, end/C), d['last'],
                            t_eval=grid/C, args=make_args(d['params']),
                            method='DOP853', rtol=RTOL, atol=ATOL,
                            max_step=MAX_STEP_BASE/C, events=make_breakdown_events())
            if not sol.success or len(sol.t) != len(grid):
                raise RuntimeError(f'{label}: {sol.message}')
            d['last'] = sol.y[:, -1].copy()
            d['parts'].append(sol.y[:, 1:])
            for i, ts in enumerate(sol.t_events):
                if len(ts) and not d['events'][i]:
                    d['events'][i].append(float(ts[0]))
                    print(f'{label}: first mode {i+1} crossing, actual t={ts[0]:.10g}, '
                          f'common time={C*ts[0]:.10g}', flush=True)
        grids.append(grid[1:])
        start = end

    t_base = np.concatenate(grids)
    T_base = t_base[-1]
    for label, d in results.items():
        C = d['C']
        y = np.concatenate(d.pop('parts'), axis=1)
        alpha = y[:2].T
        V = y[2:18].T.reshape(-1, 4, 4)
        d.update(alpha=alpha, V=V)
        for i in (1, 2):
            d[f'N{i}'] = np.abs(alpha[:, i-1])**2
            d[f'dN{i}'] = np.real(V[:, i-1, i-1])
            d[f'R{i}'] = d[f'dN{i}']/np.maximum(d[f'N{i}'], 1e-30)
        hits = [(times[0], i+1) for i, times in enumerate(d['events']) if times]
        d['t_break'], d['first_mode'] = min(hits) if hits else (None, None)
        d['t_break_mapped'] = C*d['t_break'] if hits else None
        sample_hits = np.flatnonzero(np.maximum(d['R1'], d['R2']) >= 1)
        if len(sample_hits) and (not hits or t_base[sample_hits[0]] < d['t_break_mapped']-1e-8):
            raise RuntimeError(f'{label}: missed event; reduce MAX_STEP_BASE.')
        if not hits:
            print(f'WARNING {label}: no crossing through common time {T_base:g}; '
                  'increase MAX_TIME_BASE.', flush=True)
        d.pop('last')

    base = next(d for d in results.values() if d['C']==1)
    alpha_base, V_base = base['alpha'], base['V']
    for label, d in results.items():
        bg_error = np.linalg.norm(d['alpha']/np.sqrt(d['C'])-alpha_base, axis=1) / np.maximum(np.linalg.norm(alpha_base, axis=1), 1e-30)
        V_error = np.linalg.norm(d['V']-V_base, axis=(1,2)) / np.maximum(np.linalg.norm(V_base, axis=(1,2)), 1e-30)
        print(f'{label}: max scaling errors: alpha={bg_error.max():.8g}, V={V_error.max():.8g}')

    # ============================================================
    # 6. Cycle averages over successive background maxima
    # ============================================================
    OUTPUT_DIR = Path(__file__).resolve().parent
    TRANSIENT_FOR_AVERAGE = 5.0
    BACKGROUND_CYCLES = 4
    N1_base = np.abs(alpha_base[:, 0])**2
    peaks, _ = find_peaks(N1_base, prominence=0.05*np.ptp(N1_base[t_base >= TRANSIENT_FOR_AVERAGE]))
    peaks = peaks[t_base[peaks] >= TRANSIENT_FOR_AVERAGE]
    if len(peaks) < 6:
        raise RuntimeError('Not enough background peaks for cycle averages.')
    dt_out = t_base[1] - t_base[0]
    left, center, right = N1_base[peaks-1], N1_base[peaks], N1_base[peaks+1]
    peak_times = t_base[peaks] + 0.5*dt_out*(left-right)/(left-2*center+right)
    periods = np.diff(peak_times)
    period = np.median(periods)
    cycle_mid = 0.5*(peak_times[:-1]+peak_times[1:])
    print(f'\nBackground period (base time) = {period:.10g}')
    print(f'Cycle-period range: {periods.min():.10g} to {periods.max():.10g}')
    if np.max(np.abs(periods-period))/period > 0.02:
        print('WARNING: Verify background periodicity before interpreting cycle averages.')

    def cycle_average(values):
        primitive = cumulative_trapezoid(values, t_base, initial=0.0)
        return np.diff(np.interp(peak_times, t_base, primitive))/periods

    for label, d in results.items():
        d['avg_dN1'] = cycle_average(d['dN1'])
        # Fit only full cycles preceding the breakdown, in mapped time.
        cut = d['t_break_mapped'] if d['t_break_mapped'] is not None else T_base
        mask = peak_times[1:] <= cut
        d['valid_cycles'] = mask
        for i in (1,):
            if np.count_nonzero(mask) >= 3:
                x, y = cycle_mid[mask], d[f'avg_dN{i}'][mask]
                slope, intercept = np.polyfit(x, y, 1)
                denom = np.sum((y-y.mean())**2)
                r2 = 1-np.sum((y-(slope*x+intercept))**2)/denom if denom > 0 else np.nan
                d['fit'] = (slope, intercept, r2)
                print(f'{label}: mode {i}, slope (mapped time)={slope:.8g}, fit R^2={r2:.8g}')

# ============================================================
# 7. Four-panel figure: phase diagram and quantum fluctuations
# ============================================================
plt.rcParams.update({'font.family':'serif', 'mathtext.fontset':'stix',
                     'font.size':10, 'axes.labelsize':11, 'axes.linewidth':1.1,
                     'legend.fontsize':8, 'xtick.direction':'in', 'ytick.direction':'in',
                     'pdf.fonttype':42})
colors = {1: '#c52f33', 10: 'blue'}
styles = {1: '-', 2: '--'}
xlabel = r'$C(\kappa_0 t)/\hbar$'
# APS double-column width. (a),(b) side by side; (c),(d) span both columns.
cm = 1 / 2.54
fig = plt.figure(figsize=(17.8*cm, 20.5*cm), constrained_layout=True)
gs = GridSpec(3, 2, figure=fig, height_ratios=[1.15, 1, 0.9])
ax1 = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, :])
ax_d = fig.add_subplot(gs[2, :])
axes = (ax_b, ax_c, ax_d)

# (a) Original instability region and original red/blue parameter points.
alpha_val = 3.0; g_rng, b_rng = (0.0, 2.4), (0.2, 7.0)
gn, bn = np.linspace(g_rng[0], g_rng[1], 400), np.linspace(b_rng[0], b_rng[1], 400)
G, B = np.meshgrid(gn, bn)
l1, l2, l3 = lambda_all(alpha_val, B.astype(np.complex128), G.astype(np.complex128))

ax1.contourf(G, B, (ineq_region(alpha_val, G, B) & ((np.real(l1)>1e-5)|(np.real(l2)>1e-5)|(np.real(l3)>1e-5))).astype(float),
             levels=[0.5, 1.5], colors=[(0.196, 0.804, 0.196, 0.50)], antialiased=False)

points = [(0.25,0.5),(0.5,0.5),(0.5,1),(0.5,1.3),(0.75,0.7),(0.75,1),(0.75,1.5),(0.75,2),(1,1),(1,1.5),(1,2),(1,2.5),(1,2.7),
          (1.25,1),(1.25,1.5),(1.25,2),(1.25,2.5),(1.25,3),(1.25,3.5),(1.5,1.5),(1.5,2),(1.5,2.5),(1.5,3),(1.5,3.5),(1.5,4),(1.5,4.2),
          (1.75,1.6),(1.75,2),(1.75,2.5),(1.75,3),(1.75,3.5),(1.75,4),(1.75,4.5),(1.75,4.8),(1.75,5.2),
          (2,3.5),(2,4),(2,4.5),(2,5),(2,5.3),(2,5.5),(2,5.9),(2.2,5.5),(2.2,6),(2.2,6.2),(2.2,6.5)]
pts = np.array(points)

# Coordinates are gamma=J_I/J_R and beta=p/J_R. Both scaled sets share
# the same coordinates. The actual J_R values follow the new base_params.
ax1.scatter(pts[:,0], pts[:,1], c=colors[1], s=9, linewidths=0,
            zorder=5, label=rf'$C=1,\ J_R/\kappa_0={base_params["J_R"]:g}$')
ax1.scatter(pts[:,0], pts[:,1], marker='s', facecolors='none', edgecolors=colors[10],
            s=33, linewidths=0.9, zorder=6,
            label=rf'$C=10,\ J_R/\kappa_0={10*base_params["J_R"]:g}$')
ax1.set_xlabel(r'$J_I/J_R$')
ax1.set_ylabel(r'$p/J_R$')
ax1.set_xlim(*g_rng)
ax1.set_ylim(*b_rng)
ax1.legend(loc='upper left', bbox_to_anchor=(0.10, 1.0), frameon=True)
ax1.set_title(r'$\eta_R/\kappa_0=3\times10^{-4},\quad \eta_I/\kappa_0=10^{-4}$', fontsize=10)
ax1.grid(True, ls='--', alpha=0.3)

# (b) Relative corrections and first crossing of either mode.
# Move the ratio panel to the top-right position beside the phase diagram.
for label, d in results.items():
    c = colors[d['C']]
    cut = d['t_break_mapped']
    for i in (1, 2):
        ratio = d[f'R{i}']
        ratio = np.where(ratio > 0, ratio, np.nan)
        valid = (t_base > 0) & ((t_base <= cut) if cut is not None else np.ones_like(t_base, dtype=bool))
        ax_b.semilogy(t_base[valid], ratio[valid], color=c, ls=styles[i], lw=1.1,
                      label=rf'$C={d["C"]},\ \delta N_{i}/N_{i}$')
        if cut is not None:
            invalid = (t_base > 0) & (t_base >= cut)
            ax_b.semilogy(t_base[invalid], ratio[invalid], color=c, ls=styles[i], lw=0.9, alpha=0.22)
    if cut is not None and cut <= 400.0:
        ax_b.axvline(cut, color=c, ls=':', lw=1.3)
        ax_b.plot(cut, 1.0, 'o', color=c, ms=5, zorder=5)
        ax_b.annotate(
    rf'$C(\kappa_0 t_c)/\hbar={cut:.2f}$',
    (cut, 1.0),
    xytext=(5 if cut < 100 else -5, 0.5),
    textcoords=('offset points', 'axes fraction'),
    ha='left' if cut < 100 else 'right',
    va='center',
    color=c,
    fontsize=9
)
ax_b.axhline(1.0, color='0.3', ls='--', lw=1.1)
ax_b.set_xscale('linear')
ax_b.set_xlim(0.0, 400.0)
ax_b.set_ylabel(r'$\delta N_i/N_i$')
ax_b.legend(ncol=2, loc='lower right')

# (c) Unscaled fluctuation occupation: delta N_i.
# Place the short-time fluctuation panel in the current (c) position and use scientific notation on the y-axis.
TOP_START, TOP_END = 4.0, 7.0
TOP_DT = 0.001 / 3
fine_time = np.linspace(0.0, TOP_END, int(round(TOP_END/TOP_DT))+1)
zoom = fine_time >= TOP_START
indices = np.flatnonzero(zoom)
for label, C in scaling_cases.items():
    par = make_scaled_params(base_params, C)
    y0 = np.concatenate([np.sqrt(C)*alpha0_base, V0.flatten()])
    print(f'Computing dense short-time panel for C={C} (0 to {TOP_END:g} in common time)...', flush=True)
    sol = solve_ivp(coupled_system, (0.0, TOP_END/C), y0,
                    t_eval=fine_time/C, args=make_args(par), method='DOP853',
                    rtol=RTOL, atol=ATOL, max_step=MAX_STEP_BASE/C)
    if not sol.success or len(sol.t) != len(fine_time):
        raise RuntimeError(f'{label}: dense integration failed: {sol.message}')
    for i, col in ((1, 2), (2, 7)):
        values = np.real(sol.y[col])
        lab = rf'$C={C},\ \delta N_{i}$'
        if C == 1:
            ax_c.plot(fine_time[zoom], values[zoom], color=colors[C],
                      ls=styles[i], lw=1.2, label=lab)
        else:
            idx = indices[::60]
            ax_c.plot(fine_time[idx], values[idx], color=colors[C], ls='none',
                      marker='o' if i==1 else 's', markerfacecolor='none',
                      markeredgewidth=0.9, ms=3.4, label=lab)
ax_c.set_xlim(TOP_START, TOP_END)
ax_c.set_ylabel(r'$\delta N_i$')
ax_c.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
ax_c.legend(ncol=2, loc='upper left', bbox_to_anchor=(0.08,1.0),
            columnspacing=0.8, handletextpad=0.4, handlelength=1.6)

# (d) Cycle-averaged delta N1; identical cycle indices for both C.
# Fit uses only complete cycles before breakdown for C=10.
# Markers past each case's breakdown are formal linearized extrapolations.
stride = max(1, len(cycle_mid)//55)
idx = np.arange(0, len(cycle_mid), stride)
idx = idx[::2]
for label, d in results.items():
    if d['C'] == 10 and 'fit' in d:
        slope, intercept, r2 = d['fit']
        x = cycle_mid[d['valid_cycles']]
        ax_d.plot(x, slope*x+intercept, color='black', ls='-', lw=1.25,
                  zorder=1, label='Linear fit')
for label, d in results.items():
    C = d['C']
    if C == 1:
        ax_d.plot(cycle_mid[idx], d['avg_dN1'][idx], ls='none', marker='o',
                  color=colors[C], ms=2.5, zorder=3, label=r'$C=1$')
    else:
        ax_d.plot(cycle_mid[idx], d['avg_dN1'][idx], ls='none', marker='s',
                  markerfacecolor='none', markeredgecolor=colors[C],
                  markeredgewidth=1.25, ms=6.6, zorder=4, label=r'$C=10$')
ax_d.set_xlim(0, T_base)
ax_d.set_ylabel(r'$\overline{\delta N_1}$')
ax_d.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
ax_d.legend(loc='lower right')
for ax in axes:
    ax.set_xlabel(xlabel)
for panel, ax in zip(('a','b','c','d'), (ax1, *axes)):
    ax.text(0.012, 0.97, f'({panel})', transform=ax.transAxes, ha='left', va='top',
            fontweight='bold', bbox={'facecolor':'white','edgecolor':'none','alpha':0.8,'pad':2})
    ax.tick_params(which='both', top=True, right=True)
fig.savefig(OUTPUT_DIR/'Fig_PRL_four_panels_swapped.png', dpi=300)
fig.savefig(OUTPUT_DIR/'Fig_PRL_four_panels_swapped.pdf', bbox_inches='tight')

# Save fresh long-time data only after a new full integration.
if not REUSE_SAVED_DATA:
    # Save data for later merging and restyling without reintegrating.
    for label, d in results.items():
        np.savez_compressed(OUTPUT_DIR/f'quantum_fluctuations_T400_C{d["C"]}.npz',
                            t_base=t_base, t_actual=t_base/d['C'], C=d['C'],
                            N1=d['N1'], N2=d['N2'], dN1=d['dN1'], dN2=d['dN2'],
                            R1=d['R1'], R2=d['R2'], cycle_mid=cycle_mid,
                            avg_dN1=d['avg_dN1'], valid_cycles=d['valid_cycles'],
                            period=period, t_break=np.nan if d['t_break'] is None else d['t_break'],
                            t_break_mapped=np.nan if d['t_break_mapped'] is None else d['t_break_mapped'])
    print('\n============= FIRST BREAKDOWN SUMMARY =============')
    for label, d in results.items():
        if d['t_break'] is None:
            print(f'{label}: no crossing within actual t <= {T_base/d["C"]:.8g}')
        else:
            print(f'{label}: mode {d["first_mode"]}, actual t={d["t_break"]:.10g}, mapped time={d["t_break_mapped"]:.10g}')
    print('Figures and data saved to:', OUTPUT_DIR)
print('Plots saved to:', OUTPUT_DIR, flush=True)
plt.show()

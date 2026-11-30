import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from pathlib import Path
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
# 5. Integration / optional reuse of previous covariance data
# ============================================================
import argparse
from scipy.signal import find_peaks
from scipy.integrate import cumulative_trapezoid

ROOT = Path(__file__).resolve().parent
T_OBS = 50.0                 # rescaled integration coordinate x=C*kappa_0*t/hbar; covers physical t<=5 for C=10
EPS = 0.30                   # exploratory fit ceiling, not a guarantee of perturbative accuracy
PHYSICAL_WINDOW = (3.0, 5.0) # all four panels use the same physical-time interval
X_FIT = (1.0, 3.0)           # retained only for optional reference diagnostics
T_FIT = (3.0, 8.0)           # panels (c),(d): complete cycles in common physical window
T_FIT_STRICT = (1.0, 3.0)    # original conservative reference window
CASES = (1, 10)

def load_or_integrate(C, recompute=False):
    # Previous files are valid for the same base parameters and x-grid only.
    # Recompute by default; --reuse-data explicitly uses the previously saved files.
    path = ROOT / f'Fig5_x50_C{C}.npz'
    grid = np.linspace(0., T_OBS, int(round(T_OBS/DT_OUTPUT))+1)
    y0 = np.concatenate([np.sqrt(C)*alpha0_base, V0.flatten()])
    if not recompute and path.exists():
        with np.load(path) as d:
            if (np.array_equal(d['x'], grid) and
                np.allclose(d['alpha'][0], y0[:2]) and
                np.allclose(d['V'][0], V0)):
                print(f'C={C}: reusing {path.name}', flush=True)
                return grid, d['alpha'].copy(), d['V'].copy()
        raise ValueError(f'Cached data do not match grid or initial conditions: {path}. Run without --reuse-data.')
    print(f'C={C}: integrating independent scaled ODE', flush=True)
    sol = solve_ivp(coupled_system, (0., T_OBS/C), y0,
                    t_eval=grid/C, args=make_args(make_scaled_params(base_params,C)),
                    method='DOP853', rtol=RTOL, atol=ATOL, max_step=MAX_STEP_BASE/C)
    if not sol.success or len(sol.t) != len(grid):
        raise RuntimeError(sol.message)
    alpha, V = sol.y[:2].T, sol.y[2:18].T.reshape(-1,4,4)
    np.savez_compressed(path, x=grid, alpha=alpha, V=V)
    return grid, alpha, V

def observables(x, alpha, V):
    N = abs(alpha)**2
    n = np.real(np.stack([V[:,0,0], V[:,1,1]], axis=1))
    m = np.stack([V[:,2,0], V[:,3,1]], axis=1)
    cross0 = alpha[:,0].conj()*alpha[:,1]
    k = V[:,0,1]
    var2 = N*(1+2*n) + 2*np.real(alpha.conj()**2*m)
    F = var2/N                              # strict leading-order Fano factor
    Q = F/N                                 # leading relative number variance
    loss = 0.5*np.sum(n/N, axis=1)-np.real(k/cross0)  # leading 1-|g^(1)|
    F_G = (var2+n*(n+1)+abs(m)**2)/(N+n)     # diagnostic Gaussian closure only
    g_G = abs(cross0+k)/np.sqrt(np.prod(N+n,axis=1))
    ratio = np.max(n/N,axis=1)
    err = np.max(abs(V[:,2:,2:]-V[:,:2,:2].transpose(0,2,1)-np.eye(2)))
    print(f'  max commutator error: {err:.3e}',flush=True)
    return dict(x=x,N=N,n=n,F=F,Q=Q,loss=loss,F_G=F_G,g_G=g_G,ratio=ratio)

def cycle_averages(d, eps=EPS):
    x,N=d['x'],d['N']
    # Same definition as Fig.4: successive maxima of N_1. Quadratic peak refinement.
    idx,_=find_peaks(N[:,0],prominence=.05*np.ptp(N[:,0]))
    peak=x[idx].copy()
    yl,ym,yr=N[idx-1,0],N[idx,0],N[idx+1,0]
    peak += (x[1]-x[0])*.5*(yl-yr)/(yl-2*ym+yr)
    left,right=peak[:-1],peak[1:]
    # Reject any cycle with a sampled relative correction > EPS, including boundaries.
    def max_ratio(a,b):
        i,j=np.searchsorted(x,[a,b]); return np.max(d['ratio'][max(0,i-1):min(len(x),j+1)])
    mask=np.array([max_ratio(a,b)<=eps for a,b in zip(left,right)])
    left,right=left[mask],right[mask]
    y=np.column_stack([d['F'],d['Q'],d['loss'],d['F_G'],1-d['g_G']])
    integral=cumulative_trapezoid(y,x,axis=0,initial=0.)
    # Integrate piecewise-linear samples, including fractional peak endpoints.
    def primitive(t):
        i=np.clip(np.searchsorted(x,t,side='right')-1,0,len(x)-2)
        dx=(t-x[i])[:,None]
        slope=(y[i+1]-y[i])/(x[i+1]-x[i])[:,None]
        return integral[i]+y[i]*dx+.5*slope*dx**2
    avg=(primitive(right)-primitive(left))/(right-left)[:,None]
    return dict(left=left,right=right,x=.5*(left+right),F=avg[:,:2],Q=avg[:,2:4],
                loss=avg[:,4],F_G=avg[:,5:7],loss_G=avg[:,7])

def selected(a,C,window,physical=False):
    scale=C if physical else 1
    return (a['left']/scale>=window[0]) & (a['right']/scale<=window[1])

def fit_line(x,y):
    slope,intercept=np.polyfit(x,y,1)
    r2=1-np.sum((y-(slope*x+intercept))**2)/np.sum((y-y.mean())**2)
    return slope,intercept,r2

def main():
    parser=argparse.ArgumentParser(description='Fig.5: all four panels use the same physical-time interval')
    parser.add_argument('--reuse-data',action='store_true',help='reuse the Fig5_x50_C*.npz files if present')
    args=parser.parse_args()

    data={}; cycles={}; strict_cycles={}
    for C in CASES:
        x,alpha,V=load_or_integrate(C,recompute=not args.reuse_data)
        data[C]=observables(x,alpha,V)
        cycles[C]=cycle_averages(data[C],eps=EPS)
        strict_cycles[C]=cycle_averages(data[C],eps=0.1)

    reports=[
        'All four panels use the same physical-time window '
        f'{PHYSICAL_WINDOW}; panels (a),(b) plot instantaneous quantities, '
        'panels (c),(d) plot complete-cycle averages.',
        f'Cycle-average selection ceiling: max_i(delta N_i/N_i) <= {EPS:.2f}.',
        'Important: these are leading-order Bogoliubov results; the 0.30 ceiling is an exploratory display criterion, not a guarantee of high perturbative accuracy.'
    ]

    for C in CASES:
        d=data[C]; a=cycles[C]
        t=d['x']/C
        m=(t>=PHYSICAL_WINDOW[0]) & (t<=PHYSICAL_WINDOW[1])
        reports.append(
            f'C={C}: physical-time window {PHYSICAL_WINDOW}, '
            f'F1 min={d["F"][m,0].min():.8g}, max={d["F"][m,0].max():.8g}, '
            f'min |g12|={1-d["loss"][m].max():.9f}, '
            f'max relative correction={d["ratio"][m].max():.8g}, '
            f'median relative Gaussian F1 difference='
            f'{np.median(abs(d["F_G"][m,0]-d["F"][m,0])/np.maximum(abs(d["F"][m,0]),1e-30)):.6g}'
        )
        s=selected(a,C,PHYSICAL_WINDOW,physical=True)
        tt=a['x'][s]/C
        reports.append(f'C={C}: {s.sum()} complete cycles in physical-time fit window {PHYSICAL_WINDOW}')
        for name,y in [('Q1',a['Q'][:,0]),('Q2',a['Q'][:,1]),('loss',a['loss'])]:
            slope,b,r2=fit_line(tt,y[s])
            reports.append(f'  {name}: slope={slope:.9g}, intercept={b:.9g}, R2={r2:.9g}')
        ss=selected(strict_cycles[C],C,PHYSICAL_WINDOW,physical=True)
        reports.append(f'C={C}: complete cycles satisfying strict 0.10 criterion in {PHYSICAL_WINDOW}: {ss.sum()}')

    report='\n'.join(reports)
    print(report)
    (ROOT/'Fig5_four_panels_physical_time_3to5_fit_results.txt').write_text(report+'\n',encoding='utf-8')

    # ------------------------------------------------------------
    # Four-panel figure: every panel uses physical time kappa_0 t/hbar.
    # ------------------------------------------------------------
    plt.rcParams.update({
        'font.family':'serif','mathtext.fontset':'stix','font.size':10,
        'axes.labelsize':12,'legend.fontsize':8,
        'xtick.direction':'in','ytick.direction':'in',
        'axes.linewidth':.8,'savefig.facecolor':'white'
    })
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.5),layout='constrained')
    axa,axb,axc,axd=axs.flat
    red='red'; blue='blue'
    colors={1:red,10:blue}

    # (a) F_1 only; both curves use the same physical time.
    # Plot the rapidly oscillating C=10 curve first and make it thinner,
    # so that the C=1 trajectory remains visible.
    for C in (10,1):
        d=data[C]
        t=d['x']/C
        m=(t>=PHYSICAL_WINDOW[0]) & (t<=PHYSICAL_WINDOW[1])
        axa.plot(t[m],d['F'][m,0],color=colors[C],
                 lw=.75 if C==10 else 1.25,
                 alpha=1.0,zorder=2 if C==10 else 3)
    axa.axhline(1,color='.5',ls=':',lw=.9)
    axa.set_yscale('log')
    axa.set_ylabel(r'$F_1$')
    legend_handles=[
        Line2D([0],[0],color=red,lw=1.25,label=r'$C=1$'),
        Line2D([0],[0],color=blue,lw=.8,alpha=1.0,label=r'$C=10$')]
    axa.legend(handles=legend_handles,loc='lower left',frameon=True,framealpha=0.88,edgecolor='none')

    # (b) First-order coherence, also against the same physical time.
    for C in (10,1):
        d=data[C]
        t=d['x']/C
        m=(t>=PHYSICAL_WINDOW[0]) & (t<=PHYSICAL_WINDOW[1])
        axb.plot(t[m],1-d['loss'][m],color=colors[C],
                 lw=.75 if C==10 else 1.25,
                 alpha=1.0,zorder=2 if C==10 else 3)
    axb.set_ylabel(r'$|g_{12}^{(1)}|$')
    axb.legend(handles=legend_handles,loc='lower left',frameon=False)

    # (c),(d) Complete-cycle averages versus physical time.
    # Plot mode 1 only in (c); fits use every accepted complete cycle.
    for C in CASES:
        a=cycles[C]
        s=selected(a,C,PHYSICAL_WINDOW,physical=True)
        tt=a['x'][s]/C
        col=colors[C]
        marker='o' if C==1 else 's'
        mfc=col if C==1 else 'none'
        mew=.8 if C==1 else 1.0
        # Thin the displayed C=10 markers only; no points are removed from fits.
        nshow=min(len(tt),35)
        marker_idx=np.unique(np.linspace(0,len(tt)-1,nshow).astype(int)) if len(tt) else np.array([],dtype=int)

        for ax,y,label in [
            (axc,a['Q'][:,0],r'$\overline{F_1/N_1}$'),
            (axd,a['loss'],r'$\overline{1-|g_{12}^{(1)}|}$')
        ]:
            ax.plot(tt[marker_idx],y[s][marker_idx],ls='none',marker=marker,
                    color=col,markerfacecolor=mfc,markeredgecolor=col,
                    markeredgewidth=mew,ms=3.8 if C==1 else 4.2,
                    label=rf'$C={C}$',zorder=3)
            slope,intercept,r2=fit_line(tt,y[s])
            fit_t=np.linspace(*PHYSICAL_WINDOW,300)
            ax.plot(fit_t,slope*fit_t+intercept,color=col,ls='-',lw=1.15,zorder=2)

    axc.set_ylabel(r'$\overline{F_1/N_1}$')
    axc.legend(loc='upper left',frameon=False)
    axd.set_ylabel(r'$\overline{1-|g_{12}^{(1)}|}$')
    axd.legend(loc='upper left',frameon=False)

    for panel,ax in zip(('a','b','c','d'), axs.flat):
        ax.set_xlim(*PHYSICAL_WINDOW)
        ax.set_xlabel(r'$(\kappa_0 t)/\hbar$')
        ax.tick_params(top=True,right=True)
        ax.text(1.,1.015,f'({panel})',transform=ax.transAxes,
                ha='right',va='bottom',fontsize=11)

    # Scientific notation for the small relative quantities in (c),(d).
    for ax in (axc,axd):
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2),useMathText=True)

    png_path = ROOT/'Fig5_four_panels_physical_time_3to5.png'
    pdf_path = ROOT/'Fig5_four_panels_physical_time_3to5.pdf'
    fig.savefig(png_path, dpi=350, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    print(f'Figure saved to: {png_path.resolve()}', flush=True)
    print(f'PDF saved to: {pdf_path.resolve()}', flush=True)
    print('Displaying figure window...', flush=True)
    # Show the figure automatically when the script is run.
    plt.show(block=True)
    plt.close(fig)

if __name__=='__main__':
    main()

#!/usr/bin/env python3
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '/mnt/data')
from tf_bec_reduced_validation import Params, TFValidation, Jvec, angle_diff


def choose_N(eps: float, ppc: float = 8.0, N_min: int = 96) -> int:
    N = int(math.ceil(2.0/(eps/ppc))) + 1
    N = max(N, N_min)
    # use even N to avoid a vortex exactly on a grid line for this setup
    if N % 2 == 1:
        N += 1
    return N


def wrap_angle(a):
    return np.angle(np.exp(1j*a))


def detect_one(sim: TFValidation, U: np.ndarray, ref: np.ndarray):
    vs = sim.detect_vortices(U)
    pos = [v for v in vs if v[0] == 1]
    if not pos:
        return 0, np.array([np.nan, np.nan])
    q, p = min(pos, key=lambda qp: np.linalg.norm(qp[1] - ref))
    return q, p


def boundary_indices(N: int):
    inds = []
    for i in range(N): inds.append((i,0))
    for j in range(1,N): inds.append((N-1,j))
    for i in range(N-2,-1,-1): inds.append((i,N-1))
    for j in range(N-2,0,-1): inds.append((0,j))
    return inds


def dirichlet_h_boundary(sim: TFValidation, Apos: np.ndarray, A0: np.ndarray) -> np.ndarray:
    """Boundary lift for h = theta(A0)-theta(Apos) on boundary, continuous around boundary."""
    Hbc = np.zeros((sim.N, sim.N), dtype=float)
    th0 = sim.theta(A0)
    thA = sim.theta(Apos)
    vals_grid = np.angle(np.exp(1j*(th0 - thA)))
    inds = boundary_indices(sim.N)
    vals = np.array([vals_grid[i,j] for (i,j) in inds], dtype=float)
    vals_un = np.unwrap(vals)
    # choose constant close to zero mean for numerical conditioning. This only changes global phase.
    vals_un = vals_un - np.mean(vals_un)
    for (i,j), val in zip(inds, vals_un):
        Hbc[i,j] = val
    return Hbc


def solve_weighted_h_dirichlet(sim: TFValidation, Apos: np.ndarray, A0: np.ndarray) -> np.ndarray:
    """Solve -div(rho grad h)=div(rho grad Theta_A), with h=theta(A0)-theta(A) on boundary."""
    N = sim.N; dx2 = sim.dx*sim.dx; q = sim.p.charge
    Hbc = dirichlet_h_boundary(sim, Apos, A0)
    rx = sim.X - Apos[0]; ry = sim.Y - Apos[1]
    r2 = np.maximum(rx*rx + ry*ry, (0.25*sim.dx)**2)
    grx = -2.0 * sim.p.alpha * sim.X
    gry = -2.0 * sim.p.alpha * sim.Y
    bgrid = q * (grx * (-ry/r2) + gry * (rx/r2))
    b = np.zeros(sim._nint, dtype=float)
    rho = sim.rho
    for (i,j), row in sim._idx.items():
        rhs = bgrid[i,j]
        # Boundary contributions to A h = b, A uses coefficients -rho_edge/dx2 for neighbors.
        for ii, jj, rho_edge in [
            (i+1,j,0.5*(rho[i,j]+rho[i+1,j])),
            (i-1,j,0.5*(rho[i,j]+rho[i-1,j])),
            (i,j+1,0.5*(rho[i,j]+rho[i,j+1])),
            (i,j-1,0.5*(rho[i,j]+rho[i,j-1])),
        ]:
            if ii == 0 or ii == N-1 or jj == 0 or jj == N-1:
                coeff = -rho_edge/dx2
                rhs -= coeff * Hbc[ii,jj]
        b[row] = rhs
    h_int = sim.lu.solve(b)
    h = Hbc.copy()
    for (i,j), row in sim._idx.items():
        h[i,j] = h_int[row]
    return h


def fit_grad_H_from_h(sim: TFValidation, Apos: np.ndarray, h: np.ndarray) -> np.ndarray:
    return sim.fit_grad_H(Apos, h)


def reduced_rhs_dirichlet(sim: TFValidation, Apos: np.ndarray, A0: np.ndarray, sign: str = 'bec'):
    rhoA = sim.rho_xy(Apos)
    gr = sim.grad_rho_xy(Apos)
    lead_bec = - sim.p.charge * Jvec(gr) * math.log(1.0/sim.p.eps) / rhoA
    h = solve_weighted_h_dirichlet(sim, Apos, A0)
    gH = fit_grad_H_from_h(sim, Apos, h)
    rhs_bec = lead_bec + 2.0*gH
    if sign == 'bec':
        rhs = rhs_bec
    elif sign == 'linxin':
        rhs = -rhs_bec
    else:
        raise ValueError(sign)
    return rhs, {'h':h, 'lead_bec':lead_bec, 'gradH':gH}


def ode_integrate_dirichlet(sim: TFValidation, A0: np.ndarray, times: np.ndarray, sign: str = 'bec') -> np.ndarray:
    A = A0.copy().astype(float)
    out = []
    tcur = 0.0
    dt = sim.p.ode_dt
    for target in times:
        target = float(target)
        while tcur < target - 1e-14:
            hstep = min(dt, target - tcur)
            def f(pos): return reduced_rhs_dirichlet(sim, pos, A0, sign=sign)[0]
            k1 = f(A)
            k2 = f(A + 0.5*hstep*k1)
            k3 = f(A + 0.5*hstep*k2)
            k4 = f(A + hstep*k3)
            A = A + (hstep/6.0)*(k1 + 2*k2 + 2*k3 + k4)
            tcur += hstep
        out.append(A.copy())
    return np.asarray(out)


def align_error(U, R, mask, dx, weight=None):
    if weight is None:
        inner = np.sum(np.conj(R[mask]) * U[mask])
        num_w = 1.0
        den = np.sum(np.abs(R[mask])**2) * dx*dx
        if abs(inner)>0: c = inner/abs(inner)
        else: c = 1+0j
        num = np.sum(np.abs(U[mask] - c*R[mask])**2) * dx*dx
        return math.sqrt(float(num/den)), c
    else:
        inner = np.sum(weight[mask] * np.conj(R[mask]) * U[mask])
        c = inner/abs(inner) if abs(inner)>0 else 1+0j
        den = np.sum(weight[mask]*np.abs(R[mask])**2)*dx*dx
        num = np.sum(weight[mask]*np.abs(U[mask]-c*R[mask])**2)*dx*dx
        return math.sqrt(float(num/den)), c


def reduced_singular(sim: TFValidation, A: np.ndarray, A0: np.ndarray):
    h = solve_weighted_h_dirichlet(sim, A, A0)
    phase = sim.theta(A) + h
    return sim.sqrt_rho*np.exp(1j*phase), phase, h


def reduced_core_app(sim: TFValidation, A: np.ndarray, A0: np.ndarray):
    h = solve_weighted_h_dirichlet(sim, A, A0)
    phase = sim.theta(A) + h
    R = np.sqrt((sim.X-A[0])**2 + (sim.Y-A[1])**2)
    s = math.sqrt(sim.rho_xy(A))*R/sim.p.eps
    f = np.tanh(s/math.sqrt(2.0))
    return sim.sqrt_rho*f*np.exp(1j*phase), phase, h


def compute_all_errors(sim: TFValidation, U: np.ndarray, pdeT: np.ndarray, odeT: np.ndarray, A0: np.ndarray, r_fixed: float = 0.20):
    # Singular reduced field with ODE center on fixed-distance away region.
    Us_ode, phase_ode, _ = reduced_singular(sim, odeT, A0)
    dist_p = np.sqrt((sim.X-pdeT[0])**2+(sim.Y-pdeT[1])**2)
    dist_o = np.sqrt((sim.X-odeT[0])**2+(sim.Y-odeT[1])**2)
    mask_fixed_ode = (dist_p > r_fixed) & (dist_o > r_fixed)
    mask_fixed_ode[0,:]=mask_fixed_ode[-1,:]=mask_fixed_ode[:,0]=mask_fixed_ode[:,-1]=False
    E_fixed_ode, c_fixed_ode = align_error(U, Us_ode, mask_fixed_ode, sim.dx)
    # Recentered singular reduced field using PDE center.
    Us_pde, phase_pde, _ = reduced_singular(sim, pdeT, A0)
    mask_fixed_pde = (dist_p > r_fixed)
    mask_fixed_pde[0,:]=mask_fixed_pde[-1,:]=mask_fixed_pde[:,0]=mask_fixed_pde[:,-1]=False
    E_fixed_pde, c_fixed_pde = align_error(U, Us_pde, mask_fixed_pde, sim.dx)
    # Core-regularized full-domain Uapp: ODE center and PDE center. Use all grid except boundary? include boundary too since Dirichlet is matched.
    Uapp_ode, _, _ = reduced_core_app(sim, odeT, A0)
    Uapp_pde, _, _ = reduced_core_app(sim, pdeT, A0)
    mask_all = np.ones(U.shape, dtype=bool)
    # Include boundary is okay, but omit outermost layer to avoid FD boundary artifacts in the numerical solution.
    mask_all[0,:]=mask_all[-1,:]=mask_all[:,0]=mask_all[:,-1]=False
    E_app_ode, c_app_ode = align_error(U, Uapp_ode, mask_all, sim.dx)
    E_app_pde, c_app_pde = align_error(U, Uapp_pde, mask_all, sim.dx)
    # Also compute amplitude and phase diagnostics on fixed mask with recentered field.
    amp_fixed = math.sqrt(float(np.sum((np.abs(U[mask_fixed_pde])-sim.sqrt_rho[mask_fixed_pde])**2)*sim.dx*sim.dx / (np.sum(sim.rho[mask_fixed_pde])*sim.dx*sim.dx)))
    unit_pde = U[mask_fixed_pde]/np.maximum(np.abs(U[mask_fixed_pde]), 1e-14)
    unit_red = c_fixed_pde*np.exp(1j*phase_pde[mask_fixed_pde])
    phase_unit_fixed_pde = math.sqrt(float(np.sum(sim.rho[mask_fixed_pde]*np.abs(unit_pde-unit_red)**2)*sim.dx*sim.dx / (np.sum(sim.rho[mask_fixed_pde])*sim.dx*sim.dx)))
    return {
        'r_fixed': r_fixed,
        'fixed_away_field_ODEcenter': E_fixed_ode,
        'fixed_away_field_PDEcenter_recentered': E_fixed_pde,
        'core_app_full_ODEcenter': E_app_ode,
        'core_app_full_PDEcenter_recentered': E_app_pde,
        'fixed_away_amplitude_error': amp_fixed,
        'fixed_away_phase_unit_PDEcenter': phase_unit_fixed_pde,
        'mask_fixed_ode_points': int(mask_fixed_ode.sum()),
        'mask_fixed_pde_points': int(mask_fixed_pde.sum()),
        'phase_align_fixed_ode': float(np.angle(c_fixed_ode)),
        'phase_align_fixed_pde': float(np.angle(c_fixed_pde)),
        'phase_align_app_ode': float(np.angle(c_app_ode)),
        'phase_align_app_pde': float(np.angle(c_app_pde)),
    }


def run_one(eps: float, T: float = 0.004, ppc: float = 8.0, alpha: float = 0.2, x0: float = 0.35, y0: float = 0.0, outroot: Path = Path('/mnt/data/tf_bec_eps_refined_fixed_recentered_core')):
    N = choose_N(eps, ppc)
    dx = 2/(N-1)
    dt0 = min(2e-5, 0.15*dx*dx)
    steps = max(1, int(math.ceil(T/dt0)))
    dt = T/steps
    outdir = outroot/f'eps_{eps:.3f}_N{N}'
    p = Params(N=N, eps=eps, alpha=alpha, x0=x0, y0=y0, T=T, dt=dt, output_dt=T, ode_dt=0.001, outdir=str(outdir))
    sim = TFValidation(p)
    A0 = np.array([x0,y0], dtype=float)
    # Initial condition with correct Dirichlet weighted h (zero for A0 up to constant)
    h0 = solve_weighted_h_dirichlet(sim, A0, A0)
    phase0 = sim.theta(A0) + h0
    f0 = sim.vortex_profile(A0)
    U = sim.sqrt_rho*f0*np.exp(1j*phase0)
    Ub = sim.sqrt_rho*np.exp(1j*sim.theta(A0))
    sim.apply_boundary(U, Ub)
    E0 = sim.energy(U)
    q0, pde0 = detect_one(sim, U, A0)
    for _ in range(steps):
        U = sim.rk4_step(U, Ub, dt)
    ET = sim.energy(U)
    qT, pdeT = detect_one(sim, U, pde0)
    times = np.array([0.0,T])
    odeT = ode_integrate_dirichlet(sim, A0, times, sign='bec')[-1]
    odelxT = ode_integrate_dirichlet(sim, A0, times, sign='linxin')[-1]
    errs = compute_all_errors(sim, U, pdeT, odeT, A0, r_fixed=0.20)
    outdir.mkdir(parents=True, exist_ok=True)
    # Plot final amplitude and markers.
    plt.figure(figsize=(5,4.4))
    plt.imshow(np.abs(U).T, origin='lower', extent=[-1,1,-1,1], aspect='equal')
    plt.scatter([pdeT[0]],[pdeT[1]], c='r', marker='x', label='PDE')
    plt.scatter([odeT[0]],[odeT[1]], c='w', marker='+', label='red ODE')
    circ = plt.Circle((pdeT[0],pdeT[1]),0.20,color='r',fill=False,ls='--',alpha=0.6)
    plt.gca().add_patch(circ)
    plt.colorbar(label='|U|'); plt.legend(); plt.tight_layout(); plt.savefig(outdir/'final_amp_fixed_recentered_core.png',dpi=140); plt.close()
    center = float(np.linalg.norm(pdeT-odeT))
    disp = float(np.linalg.norm((pdeT-pde0)-(odeT-A0)))
    return dict(eps=eps,N=N,dx=dx,eps_over_dx=eps/dx,T=T,dt=dt,nsteps=steps,
                initial_charge=q0, final_charge=qT,
                initial_pde_x=pde0[0], initial_pde_y=pde0[1],
                final_pde_x=pdeT[0], final_pde_y=pdeT[1],
                final_red_x=odeT[0], final_red_y=odeT[1],
                center_error=center, displacement_error=disp,
                center_error_opposite=float(np.linalg.norm(pdeT-odelxT)),
                energy_initial=E0, energy_final=ET, energy_drift=ET-E0,
                relative_energy_drift=(ET-E0)/E0,
                **errs)


def main():
    out = Path('/mnt/data/tf_bec_eps_refined_fixed_recentered_core')
    out.mkdir(parents=True, exist_ok=True)
    eps_list = [0.16,0.12,0.10,0.08,0.06]
    rows=[]
    for eps in eps_list:
        print('running eps', eps, flush=True)
        row = run_one(eps, outroot=out)
        rows.append(row)
        print(pd.Series(row).to_string(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/'tf_bec_eps_refined_fixed_recentered_core_summary.csv', index=False)
    # Power fits for selected metrics.
    metrics = ['center_error','displacement_error','fixed_away_field_ODEcenter','fixed_away_field_PDEcenter_recentered','core_app_full_ODEcenter','core_app_full_PDEcenter_recentered','fixed_away_amplitude_error','fixed_away_phase_unit_PDEcenter']
    fits=[]
    for col in metrics:
        vals = df[col].to_numpy(float); eps = df['eps'].to_numpy(float)
        m = np.isfinite(vals)&(vals>0)
        if m.sum()>=3:
            pwr, logC = np.polyfit(np.log(eps[m]), np.log(vals[m]), 1)
            fits.append({'metric':col,'power_p':pwr,'C':math.exp(logC)})
    fitdf=pd.DataFrame(fits)
    fitdf.to_csv(out/'tf_bec_eps_refined_fixed_recentered_core_powerfits.csv', index=False)
    plt.figure(figsize=(8,5.2))
    for col, lab in [
        ('fixed_away_field_ODEcenter','fixed away, ODE center'),
        ('fixed_away_field_PDEcenter_recentered','fixed away, recentered'),
        ('core_app_full_ODEcenter','core Uapp, ODE center'),
        ('core_app_full_PDEcenter_recentered','core Uapp, recentered'),
        ('center_error','center'),
        ('fixed_away_amplitude_error','amplitude away')]:
        plt.loglog(df['eps'], df[col], 'o-', label=lab)
    plt.gca().invert_xaxis(); plt.grid(True, which='both'); plt.xlabel(r'$\varepsilon$'); plt.ylabel('error')
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(out/'tf_bec_eps_refined_fixed_recentered_core_errors.png', dpi=200); plt.close()
    plt.figure(figsize=(6.4,4.6))
    plt.plot(df['eps'], df['eps_over_dx'], 'o-')
    plt.gca().invert_xaxis(); plt.grid(True); plt.xlabel(r'$\varepsilon$'); plt.ylabel(r'$\varepsilon/\Delta x$')
    plt.tight_layout(); plt.savefig(out/'tf_bec_eps_refined_fixed_recentered_core_resolution.png', dpi=200); plt.close()
    print(df.to_string(index=False)); print(fitdf.to_string(index=False))

if __name__=='__main__':
    main()

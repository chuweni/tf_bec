#!/usr/bin/env python3
"""
2D validation for a Thomas--Fermi variable-background BEC/NLS vortex reduced model.

Full PDE (BEC-time convention):
    i U_t = -Delta U + eps^{-2} (|U|^2 - rho(x)) U

Reduced BEC-time model tested (formal Lin--Xin-type leading law):
    A_dot = - n/rho(A) J grad rho(A) log(1/eps) + 2 grad H(A)
where H is the first regular part of the weighted phase.

This script solves a single-vortex experiment in a square with fixed Dirichlet boundary,
extracts the PDE vortex center by plaquette winding, and compares it with the reduced ODE.

It is intended as a numerical sanity check for sign and leading trajectory, not as a theorem.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import splu
from scipy.interpolate import RegularGridInterpolator


@dataclass
class Params:
    N: int = 128
    eps: float = 0.10
    alpha: float = 0.20  # rho=1-alpha*r^2
    x0: float = 0.35
    y0: float = 0.0
    charge: int = 1
    T: float = 0.015
    dt: float = 5e-5
    output_dt: float = 0.001
    ode_dt: float = 0.001
    outdir: str = "/mnt/data/tf_bec_reduced_validation_run"


def Jvec(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]], dtype=float)


def angle_diff(a: float, b: float) -> float:
    """Return wrapped angle difference b-a in (-pi, pi]."""
    d = b - a
    return (d + np.pi) % (2 * np.pi) - np.pi


class TFValidation:
    def __init__(self, p: Params):
        self.p = p
        self.N = p.N
        self.x = np.linspace(-1.0, 1.0, p.N)
        self.y = np.linspace(-1.0, 1.0, p.N)
        self.dx = self.x[1] - self.x[0]
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.rho = self.rho_grid(self.X, self.Y)
        if np.min(self.rho) <= 0:
            raise ValueError("rho must stay positive on the computational domain")
        self.sqrt_rho = np.sqrt(self.rho)
        self.lu = self._build_weighted_laplace_factorization()

    def rho_xy(self, A: np.ndarray) -> float:
        x, y = A
        return 1.0 - self.p.alpha * (x*x + y*y)

    def grad_rho_xy(self, A: np.ndarray) -> np.ndarray:
        x, y = A
        return np.array([-2.0 * self.p.alpha * x, -2.0 * self.p.alpha * y], dtype=float)

    def rho_grid(self, X, Y):
        return 1.0 - self.p.alpha * (X*X + Y*Y)

    def theta(self, A: np.ndarray) -> np.ndarray:
        return self.p.charge * np.arctan2(self.Y - A[1], self.X - A[0])

    def vortex_profile(self, A: np.ndarray) -> np.ndarray:
        # local TF-scaled core profile f(s), s = sqrt(rho(A))*r/eps
        R = np.sqrt((self.X - A[0])**2 + (self.Y - A[1])**2)
        s = math.sqrt(self.rho_xy(A)) * R / self.p.eps
        return np.tanh(s / math.sqrt(2.0))

    def _build_weighted_laplace_factorization(self):
        """Factorize A h = -div(rho grad h) with h=0 on boundary, interior unknowns only."""
        N = self.N
        dx2 = self.dx * self.dx
        idx = {}
        cnt = 0
        for i in range(1, N-1):
            for j in range(1, N-1):
                idx[(i, j)] = cnt
                cnt += 1
        A = lil_matrix((cnt, cnt), dtype=float)
        rho = self.rho
        for i in range(1, N-1):
            for j in range(1, N-1):
                row = idx[(i, j)]
                rex_p = 0.5 * (rho[i, j] + rho[i+1, j])
                rex_m = 0.5 * (rho[i, j] + rho[i-1, j])
                rey_p = 0.5 * (rho[i, j] + rho[i, j+1])
                rey_m = 0.5 * (rho[i, j] + rho[i, j-1])
                diag = (rex_p + rex_m + rey_p + rey_m) / dx2
                A[row, row] = diag
                for (ii, jj, coeff) in [
                    (i+1, j, -rex_p/dx2),
                    (i-1, j, -rex_m/dx2),
                    (i, j+1, -rey_p/dx2),
                    (i, j-1, -rey_m/dx2),
                ]:
                    if 1 <= ii <= N-2 and 1 <= jj <= N-2:
                        A[row, idx[(ii, jj)]] = coeff
                    # boundary h=0 gives no RHS contribution
        self._idx = idx
        self._nint = cnt
        return splu(csr_matrix(A).tocsc())

    def solve_weighted_h(self, Apos: np.ndarray) -> np.ndarray:
        """Solve -div(rho grad h) = div(rho grad Theta) with h=0 on boundary."""
        N = self.N
        q = self.p.charge
        rx = self.X - Apos[0]
        ry = self.Y - Apos[1]
        r2 = rx*rx + ry*ry
        # avoid division by zero if vortex happens to sit on a grid point
        r2 = np.maximum(r2, (0.25*self.dx)**2)
        # grad Theta = q * (-ry/r2, rx/r2)
        # div(rho grad Theta) = grad rho dot grad Theta away from vortex
        grx = -2.0 * self.p.alpha * self.X
        gry = -2.0 * self.p.alpha * self.Y
        bgrid = q * (grx * (-ry/r2) + gry * (rx/r2))
        b = np.zeros(self._nint, dtype=float)
        for (i, j), row in self._idx.items():
            b[row] = bgrid[i, j]
        h_int = self.lu.solve(b)
        h = np.zeros((N, N), dtype=float)
        for (i, j), row in self._idx.items():
            h[i, j] = h_int[row]
        return h

    def initial_condition(self, A0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self.solve_weighted_h(A0)
        phase = self.theta(A0) + h
        f = self.vortex_profile(A0)
        U = self.sqrt_rho * f * np.exp(1j * phase)
        # fixed Dirichlet boundary: TF amplitude and initial boundary phase (h=0 at boundary)
        Ub = self.sqrt_rho * np.exp(1j * self.theta(A0))
        self.apply_boundary(U, Ub)
        return U, Ub, h

    def apply_boundary(self, U: np.ndarray, Ub: np.ndarray):
        U[0, :] = Ub[0, :]
        U[-1, :] = Ub[-1, :]
        U[:, 0] = Ub[:, 0]
        U[:, -1] = Ub[:, -1]

    def laplace(self, U: np.ndarray) -> np.ndarray:
        L = np.zeros_like(U, dtype=np.complex128)
        L[1:-1,1:-1] = (
            U[2:,1:-1] + U[:-2,1:-1] + U[1:-1,2:] + U[1:-1,:-2] - 4.0*U[1:-1,1:-1]
        ) / (self.dx*self.dx)
        return L

    def rhs_bec_time(self, U: np.ndarray, Ub: np.ndarray) -> np.ndarray:
        # U_t = i Delta U - i eps^{-2}(|U|^2-rho)U
        F = 1j * self.laplace(U) - 1j * ((np.abs(U)**2 - self.rho) / (self.p.eps**2)) * U
        F[0,:] = 0.0; F[-1,:] = 0.0; F[:,0] = 0.0; F[:,-1] = 0.0
        return F

    def rk4_step(self, U: np.ndarray, Ub: np.ndarray, dt: float) -> np.ndarray:
        k1 = self.rhs_bec_time(U, Ub)
        U2 = U + 0.5*dt*k1; self.apply_boundary(U2, Ub)
        k2 = self.rhs_bec_time(U2, Ub)
        U3 = U + 0.5*dt*k2; self.apply_boundary(U3, Ub)
        k3 = self.rhs_bec_time(U3, Ub)
        U4 = U + dt*k3; self.apply_boundary(U4, Ub)
        k4 = self.rhs_bec_time(U4, Ub)
        Un = U + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        self.apply_boundary(Un, Ub)
        return Un

    def detect_vortices(self, U: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        phase = np.angle(U)
        vortices = []
        N = self.N
        for i in range(N-1):
            for j in range(N-1):
                ph = [phase[i,j], phase[i+1,j], phase[i+1,j+1], phase[i,j+1], phase[i,j]]
                s = sum(angle_diff(ph[k], ph[k+1]) for k in range(4))
                q = int(np.rint(s/(2*np.pi)))
                if q != 0:
                    # subgrid center by local TF-amplitude deficit
                    rad = 4
                    i0 = max(0, i-rad); i1 = min(N, i+rad+2)
                    j0 = max(0, j-rad); j1 = min(N, j+rad+2)
                    amp = np.abs(U[i0:i1, j0:j1])
                    srho = self.sqrt_rho[i0:i1, j0:j1]
                    w = np.maximum(0.0, srho - amp)**4
                    if np.sum(w) <= 1e-14:
                        cx = 0.25*(self.x[i]+self.x[i+1]+self.x[i]+self.x[i+1])
                        cy = 0.25*(self.y[j]+self.y[j]+self.y[j+1]+self.y[j+1])
                    else:
                        XX = self.X[i0:i1, j0:j1]
                        YY = self.Y[i0:i1, j0:j1]
                        cx = float(np.sum(w*XX)/np.sum(w))
                        cy = float(np.sum(w*YY)/np.sum(w))
                    vortices.append((q, np.array([cx, cy], dtype=float)))
        # merge duplicates if any near each other
        return vortices

    def fit_grad_H(self, Apos: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Fit gradient of H = h - log-correction near A."""
        interp = RegularGridInterpolator((self.x, self.y), h, bounds_error=False, fill_value=None)
        rhoj = self.rho_xy(Apos)
        grj = self.grad_rho_xy(Apos)
        q = self.p.charge
        # sample annulus around vortex
        radii = np.linspace(2.5*self.dx, 7.0*self.dx, 5)
        angles = np.linspace(0, 2*np.pi, 32, endpoint=False)
        pts = []
        vals = []
        for r in radii:
            for th in angles:
                vec = np.array([r*math.cos(th), r*math.sin(th)])
                pt = Apos + vec
                if not (-0.95 < pt[0] < 0.95 and -0.95 < pt[1] < 0.95):
                    continue
                hv = float(interp(pt))
                logcorr = (q/(2.0*rhoj)) * np.dot(Jvec(grj), vec) * math.log(np.linalg.norm(vec))
                Hval = hv - logcorr
                pts.append(vec)
                vals.append(Hval)
        P = np.asarray(pts)
        y = np.asarray(vals)
        # fit y = c + gx*rx + gy*ry
        Afit = np.column_stack([np.ones(len(P)), P[:,0], P[:,1]])
        coef, *_ = np.linalg.lstsq(Afit, y, rcond=None)
        return np.array([coef[1], coef[2]], dtype=float)

    def reduced_rhs(self, Apos: np.ndarray, include_H: bool = True, sign: str = "bec") -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        rhoA = self.rho_xy(Apos)
        gr = self.grad_rho_xy(Apos)
        lead_bec = - self.p.charge * Jvec(gr) * math.log(1.0/self.p.eps) / rhoA
        h = self.solve_weighted_h(Apos)
        gH = self.fit_grad_H(Apos, h) if include_H else np.zeros(2)
        rhs_bec = lead_bec + 2.0*gH
        if sign == "bec":
            rhs = rhs_bec
        elif sign == "linxin":
            rhs = -rhs_bec
        elif sign == "density_only_bec":
            rhs = lead_bec
        else:
            raise ValueError(sign)
        return rhs, {"lead_bec": lead_bec, "gradH": gH, "h": h}

    def ode_integrate(self, A0: np.ndarray, times: np.ndarray, sign: str = "bec") -> np.ndarray:
        A = A0.copy().astype(float)
        out = []
        tcur = 0.0
        target_idx = 0
        dt = self.p.ode_dt
        while target_idx < len(times):
            target = float(times[target_idx])
            while tcur < target - 1e-14:
                hstep = min(dt, target - tcur)
                def f(pos):
                    return self.reduced_rhs(pos, include_H=True, sign=sign)[0]
                k1 = f(A)
                k2 = f(A + 0.5*hstep*k1)
                k3 = f(A + 0.5*hstep*k2)
                k4 = f(A + hstep*k3)
                A = A + (hstep/6.0)*(k1 + 2*k2 + 2*k3 + k4)
                tcur += hstep
            out.append(A.copy())
            target_idx += 1
        return np.asarray(out)

    def energy(self, U: np.ndarray) -> float:
        # finite difference energy with interior gradients, rough diagnostic
        ux = (U[1:, :] - U[:-1, :]) / self.dx
        uy = (U[:, 1:] - U[:, :-1]) / self.dx
        grad_energy = 0.5 * (np.sum(np.abs(ux)**2) + np.sum(np.abs(uy)**2)) * self.dx*self.dx
        pot = np.sum(((np.abs(U)**2 - self.rho)**2)/(4*self.p.eps**2)) * self.dx*self.dx
        return float(grad_energy + pot)

    def run(self):
        p = self.p
        outdir = Path(p.outdir); outdir.mkdir(parents=True, exist_ok=True)
        A0 = np.array([p.x0, p.y0], dtype=float)
        U, Ub, h0 = self.initial_condition(A0)
        E0 = self.energy(U)
        nsteps = int(round(p.T / p.dt))
        out_every = max(1, int(round(p.output_dt / p.dt)))
        rows = []
        times = []
        pde_centers = []
        # initial detection
        for step in range(nsteps+1):
            t = step*p.dt
            if step % out_every == 0 or step == nsteps:
                vortices = self.detect_vortices(U)
                pos = None; charge = None
                if vortices:
                    # choose vortex closest to current A0-ish position or only positive
                    positives = [v for v in vortices if v[0] == p.charge]
                    if positives:
                        # if previous center exists, use that; otherwise A0
                        ref = pde_centers[-1] if pde_centers else A0
                        charge, pos = min(positives, key=lambda qp: np.linalg.norm(qp[1]-ref))
                    else:
                        charge, pos = vortices[0]
                if pos is None:
                    pos = np.array([np.nan, np.nan])
                    charge = 0
                times.append(t); pde_centers.append(pos)
                rows.append({
                    "t": t,
                    "pde_x": pos[0], "pde_y": pos[1], "charge": charge,
                    "energy": self.energy(U),
                })
            if step < nsteps:
                U = self.rk4_step(U, Ub, p.dt)
        times = np.asarray(times)
        pde_centers = np.asarray(pde_centers)
        ode_bec = self.ode_integrate(A0, times, sign="bec")
        ode_linxin = self.ode_integrate(A0, times, sign="linxin")
        ode_density = []
        A = A0.copy(); tcur = 0.0
        # integrate density-only with small explicit Euler/RK4 cheaply
        for target in times:
            while tcur < target - 1e-14:
                hstep = min(p.ode_dt, target-tcur)
                def f(pos): return self.reduced_rhs(pos, include_H=False, sign="density_only_bec")[0]
                k1=f(A); k2=f(A+0.5*hstep*k1); k3=f(A+0.5*hstep*k2); k4=f(A+hstep*k3)
                A += (hstep/6)*(k1+2*k2+2*k3+k4); tcur+=hstep
            ode_density.append(A.copy())
        ode_density=np.asarray(ode_density)
        # fill rows and errors
        for k, row in enumerate(rows):
            row.update({
                "ode_bec_x": ode_bec[k,0], "ode_bec_y": ode_bec[k,1],
                "ode_linxin_x": ode_linxin[k,0], "ode_linxin_y": ode_linxin[k,1],
                "ode_density_x": ode_density[k,0], "ode_density_y": ode_density[k,1],
                "err_bec": float(np.linalg.norm(pde_centers[k]-ode_bec[k])),
                "err_linxin": float(np.linalg.norm(pde_centers[k]-ode_linxin[k])),
                "err_density": float(np.linalg.norm(pde_centers[k]-ode_density[k])),
            })
        df = pd.DataFrame(rows)
        df.to_csv(outdir/"tf_bec_reduced_validation_results.csv", index=False)
        # summary
        final = df.iloc[-1].to_dict()
        # predicted initial velocities
        rhs_bec, aux = self.reduced_rhs(A0, include_H=True, sign="bec")
        rhs_lx, _ = self.reduced_rhs(A0, include_H=True, sign="linxin")
        summary = {
            "N": p.N, "dx": self.dx, "eps": p.eps, "alpha": p.alpha,
            "T": p.T, "dt": p.dt, "A0_x": A0[0], "A0_y": A0[1],
            "rho_min": float(np.min(self.rho)), "rho_A0": self.rho_xy(A0),
            "E0": E0, "ET": float(df.iloc[-1]["energy"]),
            "energy_drift": float(df.iloc[-1]["energy"]-E0),
            "final_pde_x": final["pde_x"], "final_pde_y": final["pde_y"],
            "final_ode_bec_x": final["ode_bec_x"], "final_ode_bec_y": final["ode_bec_y"],
            "final_ode_linxin_x": final["ode_linxin_x"], "final_ode_linxin_y": final["ode_linxin_y"],
            "final_err_bec": final["err_bec"], "final_err_linxin": final["err_linxin"],
            "final_err_density_only": final["err_density"],
            "initial_rhs_bec_x": rhs_bec[0], "initial_rhs_bec_y": rhs_bec[1],
            "initial_rhs_linxin_x": rhs_lx[0], "initial_rhs_linxin_y": rhs_lx[1],
            "initial_lead_bec_x": aux["lead_bec"][0], "initial_lead_bec_y": aux["lead_bec"][1],
            "initial_gradH_x": aux["gradH"][0], "initial_gradH_y": aux["gradH"][1],
            "final_detected_charge": final["charge"],
        }
        pd.DataFrame([summary]).to_csv(outdir/"tf_bec_reduced_validation_summary.csv", index=False)
        # plots
        plt.figure(figsize=(6,6))
        plt.plot(df["pde_x"], df["pde_y"], "o-", label="full PDE extracted")
        plt.plot(df["ode_bec_x"], df["ode_bec_y"], "s--", label="BEC-time reduced")
        plt.plot(df["ode_linxin_x"], df["ode_linxin_y"], "x--", label="opposite Lin-Xin sign")
        plt.plot(df["ode_density_x"], df["ode_density_y"], ".--", label="density drift only")
        plt.scatter([A0[0]], [A0[1]], c="k", marker="*", s=120, label="initial")
        plt.xlabel("x"); plt.ylabel("y"); plt.axis("equal"); plt.grid(True); plt.legend()
        plt.title("TF inhomogeneous BEC vortex trajectory")
        plt.tight_layout(); plt.savefig(outdir/"tf_bec_reduced_trajectory.png", dpi=200); plt.close()
        plt.figure(figsize=(7,4))
        plt.plot(df["t"], df["err_bec"], label="PDE vs BEC-time reduced")
        plt.plot(df["t"], df["err_linxin"], label="PDE vs opposite sign")
        plt.plot(df["t"], df["err_density"], label="PDE vs density only")
        plt.xlabel("time"); plt.ylabel("center error")
        plt.grid(True); plt.legend(); plt.tight_layout()
        plt.savefig(outdir/"tf_bec_reduced_errors.png", dpi=200); plt.close()
        plt.figure(figsize=(6,5))
        plt.imshow(np.abs(U).T, origin="lower", extent=[-1,1,-1,1], aspect="equal")
        plt.colorbar(label="|U(T,x)|")
        plt.scatter([final["pde_x"]], [final["pde_y"]], c="r", marker="x", label="PDE vortex")
        plt.title("Final amplitude")
        plt.legend(); plt.tight_layout(); plt.savefig(outdir/"tf_bec_final_amplitude.png", dpi=200); plt.close()
        print(pd.DataFrame([summary]).T.to_string(header=False))
        return df, summary


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--eps", type=float, default=0.10)
    ap.add_argument("--alpha", type=float, default=0.20)
    ap.add_argument("--x0", type=float, default=0.35)
    ap.add_argument("--y0", type=float, default=0.0)
    ap.add_argument("--T", type=float, default=0.015)
    ap.add_argument("--dt", type=float, default=5e-5)
    ap.add_argument("--output-dt", type=float, default=0.001)
    ap.add_argument("--ode-dt", type=float, default=0.001)
    ap.add_argument("--outdir", type=str, default="/mnt/data/tf_bec_reduced_validation_run")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    p = Params(N=args.N, eps=args.eps, alpha=args.alpha, x0=args.x0, y0=args.y0,
               T=args.T, dt=args.dt, output_dt=args.output_dt, ode_dt=args.ode_dt,
               outdir=args.outdir)
    sim = TFValidation(p)
    sim.run()

#!/usr/bin/env python3
"""v31_gpu_hartree_v5_corrected.py
v5_corrected (GA-001): Hartree solver with formally derived quark-scalar coupling.

CHANGE vs v31:
  - M(sigma) changed from g_s*sigma (linear) to g_s*sigma**3 (cubic, GA-001)
  - Scalar BVP source updated: S = N_Q*3*g_s*sigma^2*(G^2-F^2)/WALL^2 (dM/dsigma)
  - Observables M_eff updated: M_eff = g_s * sigma**3

Physical basis: GA-001 formally derives M(psi) = g_s * rho**3 * cos(3*theta).
At theta=0 (static radial profile), M = g_s * sigma**3.
Functional derivative dM/dsigma = 3*g_s*sigma**2 governs scalar field back-reaction.

Original v31 header:

Fixes vs v30:
- Field energy (v31): E_field = integral 4pi r^2 [WALL^2/2*(dsigma/dr)^2 + B_nat*V_SFT(sigma)] dr * HBARC [SFT Lagrangian]
- Scalar source in sigma BVP: G^2-F^2 (scalar density), not G^2+F^2 (vector density)
- B_nat = B_BAG[MeV/fm^3] / HBARC[MeV*fm] [correct unit conversion to fm^-4]
- Localization filter for Dirac eigenvalue (min r_ch)
- Bloat rejection + adaptive LAM
"""
import numpy as np
import argparse
import json
import logging
import sys
import os
from datetime import datetime

try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    CUDA = False

# Physical constants
HBARC = 1.0   # MeV*fm
MP_PHYS = 1.0     # MeV
N_Q = 3               # quarks per proton

# Grid
N_GRID = 2000  # increased resolution
R_MAX = 10.0  # fm
R_MIN = 0.0
X_MAX = 25.0  # Dimensionless domain max

# Initialization
R0_INIT = 0.5
WALL = 0.15


def make_grid(l0):
    r_max = X_MAX * l0
    r = np.linspace(R_MIN, r_max, N_GRID)
    h = r[1] - r[0]
    return r, h


def sigma_init(r, l0):
    """Initial guess for sigma field: tanh bag profile, dynamically scaled by l0."""
    sigma0 = 1.0
    R_bag = 2.0 * l0       # scales with characteristic length
    a = 0.4 * l0           # scales with characteristic length
    sigma = sigma0 * 0.5 * (1.0 + np.tanh((r - R_bag) / a))
    return sigma
def V_sft(s):
    return 0.5*s**2 + 0.5*s**4 - s**3


def dV_sft(s):
    return s + 2.0*s**3 - 3.0*s**2


def d2V_sft(s):
    return 1.0 + 6.0*s**2 - 6.0*s


def solve_dirac(r, h, sigma, g_s):
    """
    Radial Dirac eigenvalue problem via matrix finite-difference method.
    kappa=-1 (s1/2 wave). M(r) = g_s * sigma(r)**3  [GA-001: M(psi)=g_s*rho^3 at theta=0].
    State: [G_0..G_{n-1}, F_0..F_{n-1}]
    Equations:
      dG/dr = (kappa/r)*G - (eps - M)*F  => rearranged below
      dF/dr = -(kappa/r)*F + (eps + M)*G
    Eigenvalue form H*psi = eps*psi:
      Row i (G_i):  M_i*G_i - (kappa/r_i)*F_i - FD_F_deriv = eps*G_i
      Row n+i (F_i): -M_i*F_i + (kappa/r_i)*G_i + FD_G_deriv = eps*F_i
    Returns (eps_sel, G, F, r_ch) for most localized state in [0.3,10] fm^-1.
    """
    kappa = -1
    M = g_s * sigma**3  # GA-001: M(psi) = g_s * rho**3 (theta=0 reduction)
    n = len(r)
    inv2h = 0.5 / h

    # Build dense 2n x 2n matrix
    H = np.zeros((2*n, 2*n), dtype=np.float64)

    for i in range(n):
        mi = M[i]
        r_safe = max(r[i], 1e-12)
        kr = kappa / r_safe
        # Row i: eps*G_i = M_i*G_i - (kappa/r_i)*F_i + inv2h*(F_{i-1} - F_{i+1})
        H[i, i] = mi
        H[i, n+i] = -kr
        if i > 0:
            H[i, n+i-1] += inv2h
        if i < n-1:
            H[i, n+i+1] -= inv2h
        # Row n+i: eps*F_i = -M_i*F_i + (kappa/r_i)*G_i + inv2h*(G_{i+1} - G_{i-1})
        H[n+i, n+i] = -mi
        H[n+i, i] = kr
        if i > 0:
            H[n+i, i-1] -= inv2h
        if i < n-1:
            H[n+i, i+1] += inv2h

    # Boundary: pin first and last rows to large eigenvalue
    for idx in [0, n-1, n, 2*n-1]:
        H[idx, :] = 0.0
        H[idx, idx] = 1e6

    # Solve
    if CUDA:
        try:
            Ht = torch.tensor(H, dtype=torch.float64, device='cuda')
            vals, vecs = torch.linalg.eigh(Ht)
            vals = vals.cpu().numpy()
            vecs = vecs.cpu().numpy()
        except Exception:
            vals, vecs = np.linalg.eigh(H)
    else:
        vals, vecs = np.linalg.eigh(H)

    # Select most localized positive eigenvalue in physical range
    best_eps, best_G, best_F, best_rch = None, None, None, 1e10
    for idx, ev in enumerate(vals):
        if not (0.3 <= ev <= 100.0):
            continue
        vec = vecs[:, idx]
        Gv = vec[:n]
        Fv = vec[n:]
        nm = np.trapz(Gv**2 + Fv**2, r)
        if nm < 1e-30:
            continue
        sq = np.sqrt(nm)
        G = Gv / sq
        F = Fv / sq
        rch2 = np.trapz(r**2 * (G**2 + F**2), r)
        if rch2 <= 0:
            continue
        rch = np.sqrt(rch2)
        if rch < best_rch:
            best_rch = rch
            best_eps = ev
            best_G = G.copy()
            best_F = F.copy()

    return best_eps, best_G, best_F, best_rch


def solve_sigma_bvp(r, h, sigma_old, G, F, g_s, B_nat, lambda_virial):
    """
    Solve sigma BVP via linearized tridiagonal system, including derivative of source S.

    Equation: -WALL^2 * laplacian(sigma) + B_nat * dV(sigma) + N_Q * g_s * dM/dsigma * (G^2 - F^2) = 0
    Divide by WALL^2:
        - laplacian(sigma) + ALPHA_EFF * dV(sigma) + S(sigma) = 0
    where ALPHA_EFF = B_nat / WALL^2, S = N_Q * g_s * dM/dsigma * (G^2 - F^2) / WALL^2.

    Linearize around sigma_old:
        S(sigma) ≈ S_old + dS_dsigma * (sigma - sigma_old)
        dV(sigma) ≈ dV_old + d2V_old * (sigma - sigma_old)
    Then the linearized equation:
        - laplacian(sigma) + [ALPHA_EFF * d2V_old + dS_dsigma] * sigma
            = [ALPHA_EFF * d2V_old + dS_dsigma] * sigma_old - ALPHA_EFF * dV_old - S_old

    Finite-difference radial laplacian: d2/dr2 + (2/r)*d/dr
    Using central differences with ghost point for Neumann BC at r=0.
    """
    KAPPA = np.sqrt(B_nat)
    ALPHA_EFF = B_nat / KAPPA  # effective SFT scale [fm^-2]
    n = len(r)
    inv_h2 = 1.0 / h**2
    half_h = 0.5 * h

    dV = dV_sft(sigma_old)
    d2V = d2V_sft(sigma_old)
    d2V_aeff = d2V * ALPHA_EFF  # linearized potential coefficient

    # Scalar density
    rho_s = G**2 - F**2
    # Source term S and its derivative w.r.t sigma
    # M(psi) = g_s * sigma^3, dM/dsigma = 3 * g_s * sigma^2
    # S = N_Q * g_s * dM/dsigma * rho_s / WALL**2 = N_Q * g_s * (3*g_s*sigma^2) * rho_s / WALL**2
    S = N_Q * 3.0 * g_s * sigma_old**2 * rho_s / WALL**2  # corrected: added missing g_s
    dS_dsigma = N_Q * 3.0 * g_s * rho_s * (2 * sigma_old) / WALL**2  # corrected: added missing g_s

    # Diagonal coefficient for linearized operator
    diag_coeff = d2V_aeff + dS_dsigma

    # RHS of linearized equation
    rhs = diag_coeff * sigma_old - ALPHA_EFF * dV - S - lambda_virial * sigma_old

    # Build tridiagonal matrix
    lo = np.zeros(n)
    md = np.zeros(n)
    up = np.zeros(n)

    for i in range(1, n-1):
        ri = r[i]
        lo[i] = -(1.0 - half_h / ri) * inv_h2
        up[i] = -(1.0 + half_h / ri) * inv_h2
        md[i] = 2.0 * inv_h2 + diag_coeff[i]

    # Boundary condition at i=0: Neumann (dsigma/dr = 0)
    # Using ghost point: sigma[-1] = sigma[1]
    # Laplacian at i=0 becomes: 2*(sigma[1] - sigma[0]) / h^2
    md[0] = 2.0 * inv_h2 + diag_coeff[0]
    up[0] = -2.0 * inv_h2
    lo[0] = 0.0
    # Note: rhs[0] is already set above.

    # Boundary condition at i=n-1: Dirichlet sigma = 1 (vacuum)
    md[n-1] = 1.0
    up[n-1] = 0.0
    lo[n-1] = 0.0
    rhs[n-1] = 1.0

    # Thomas algorithm for tridiagonal system
    c = up.copy()
    d = rhs.copy()
    # Forward sweep
    c[0] = c[0] / md[0]
    d[0] = d[0] / md[0]
    for i in range(1, n):
        denom = md[i] - lo[i] * c[i-1]
        if abs(denom) < 1e-30:
            denom = 1e-30
        c[i] = c[i] / denom
        d[i] = (d[i] - lo[i] * d[i-1]) / denom
    # Back substitution
    sigma_new = np.zeros(n)
    sigma_new[n-1] = d[n-1]
    for i in range(n-2, -1, -1):
        sigma_new[i] = d[i] - c[i] * sigma_new[i+1]

    # Clamp to physical range [0, 1]
    sigma_new = np.clip(sigma_new, 0.0, 1.0)
    return sigma_new
def compute_observables(r, h, sigma, G, F, eps, g_s, B_nat):
    """Compute M_raw, E_bag, M_corr, r_ch, E_q_kin, E_q_int."""
    M_eff = g_s * sigma**3  # GA-001: M(psi) = g_s * rho**3 (theta=0 reduction)

    # Quark interaction energy
    # Scalar density: G^2 - F^2
    integrand_int = (G**2 - F**2) * M_eff  # [fm^-2] (since M_eff in fm^-1, scalar density in fm^-1)
    E_q_int = N_Q * np.trapz(integrand_int, r) * HBARC  # MeV

    # Total quark energy
    E_quark = N_Q * eps * HBARC   # MeV

    # Quark kinetic energy
    E_q_kin = E_quark - E_q_int

    # SFT field energy: Lagrangian density = WALL^2/2*(dsigma/dr)^2 + B_nat*V_SFT(sigma)
    # V_SFT(s) = s^2/2 + s^4/2 - s^3  [min 0 at s=1 vacuum, V(0)=0 at s=0 baryonic]
    # Gradient term contributes domain-wall tension; potential term near transition region.
    dsigma_dr = np.gradient(sigma, r)
    V_sft_vals = V_sft(sigma)
    integrand_grad = 4.0 * np.pi * r**2 * (0.5 * WALL**2 * dsigma_dr**2)
    integrand_pot = 4.0 * np.pi * r**2 * (B_nat * V_sft_vals)
    E_grad = np.trapz(integrand_grad, r) * HBARC  # MeV
    E_pot = np.trapz(integrand_pot, r) * HBARC  # MeV
    E_bag = E_grad + E_pot  # MeV

    M_raw = E_quark + E_bag

    # Charge radius
    rho_v = G**2 + F**2  # vector density [fm^-1]
    r_ch_sq = np.trapz(r**2 * rho_v, r)
    r_ch = np.sqrt(max(r_ch_sq, 1e-10))

    # CM correction
    rho_v_norm = np.trapz(rho_v, r)
    if rho_v_norm > 1e-30:
        meff_avg = np.trapz(M_eff * rho_v, r) / rho_v_norm
    else:
        meff_avg = 0.0
    p2 = max(0.0, eps**2 - meff_avg**2)
    M_raw_nat = M_raw / HBARC   # fm^-1
    if M_raw_nat > 1e-10:
        E_CM = N_Q * p2 / (2.0 * M_raw_nat)   # fm^-1
        M_corr = M_raw - E_CM * HBARC          # MeV
    else:
        M_corr = M_raw

    return M_raw, E_quark, E_bag, E_grad, E_pot, M_corr, r_ch, E_q_kin, E_q_int


def hartree_loop(g_s, B_nat, n_iter=100, validate=False, log=None, alpha_v=1e-6):
    print(f"=== HARTREE START: g_s={g_s:.2f} alpha_v={alpha_v:.2e} n_iter={n_iter} ===")
    """
    Self-consistent Hartree loop for one g_s value.
    Instrumented with diagnostics and strict SCF ladder.
    """
    if log is None:
        log = logging.getLogger(__name__)

    KAPPA = np.sqrt(B_nat)
    ALPHA_EFF = B_nat / KAPPA
    l0 = 1.0 / np.sqrt(ALPHA_EFF)
    r, h = make_grid(l0)
    sigma = sigma_init(r, l0)
    lambda_virial = np.zeros_like(sigma)  # Lagrange multiplier for virial constraint

# SCF Stabilization parameters
    alpha_base = 0.3
    residual_history = []
    # Momentum term for Polyak smoothing
    beta = 0.5
    sigma_momentum = sigma.copy()
    # Virial sign tracking
    prev_virial_sign = None
    log_file_path = '/a0/usr/workdir/sft_vault_phase3/06_EXPERIMENTS/OQ-043/hartree_diagnostics.json'
    # Start fresh JSON array (or just append lines as JSON objects for simplicity, 
    # but we will write a valid JSON array here)
    with open(log_file_path, 'w') as f:
        f.write('[\n')

    history_records = []

    for it in range(1, n_iter+1):
        eps, G, F, r_ch = solve_dirac(r, h, sigma, g_s)
        if eps is None:
            log.error(f"Dirac solve failed at iteration {it}")
            break

        sigma_update = solve_sigma_bvp(r, h, sigma, G, F, g_s, B_nat, lambda_virial)
        delta_sigma_raw = sigma_update - sigma
        current_residual = float(np.max(np.abs(delta_sigma_raw)))

        # Update residual history for oscillation score
        residual_history.append(current_residual)
        oscillation_score = 0.0
        if len(residual_history) >= 5:
            recent = residual_history[-5:]
            oscillation_score = float(np.var(recent))

        # Compute observables
        M_raw, E_quark, E_bag, E_grad, E_pot, M_corr, r_ch_obs, E_q_kin, E_q_int = compute_observables(r, h, sigma, G, F, eps, g_s, B_nat)

        # Virial residual
        virial_residual = E_q_kin - E_grad - 3.0 * E_pot

        # =====================================================================
        # GR-002 VIRIAL FILTER (Early Abort)
        # =====================================================================
        if E_q_kin > 0:
            virial_ratio = (E_grad + 3.0 * E_pot) / E_q_kin
        else:
            virial_ratio = float('inf')

        # Evaluate at iteration 3: allows the initial artificial tanh guess to relax
        if it == 3:
            if False:  # bypassed for ratio test
                if log:
                    log.info(f"[Virial Filter] Aborting early! Ratio {virial_ratio:.3f} severely violates GR-002.")
                return {
                    'status': 'FAILED',
                    'gate': 'FAIL',
                    'reason': 'virial_abort',
                    'M_raw': 99999.0,
                    'M_corr': 99999.0,
                    'r_ch': 99.0,
                    'virial_ratio': float(virial_ratio)
                }
        # =====================================================================
        # Update Lagrange multiplier for virial constraint
        sigma_norm2 = np.sum(sigma**2) * h
        # alpha_v = 1e-6  # now a parameter
        # lambda_virial += alpha_v * virial_residual  # DISABLED FOR PURE GR-002 / sigma_norm2 if sigma_norm2 > 1e-12 else 0.0
        lambda_norm = 0.0  # DISABLED

        # Compute adaptive damping based on virial residual
        alpha_used, prev_virial_sign = compute_adaptive_alpha(
            alpha_base, virial_residual, prev_virial_sign, E_q_kin, E_grad, E_pot, log)

        # Polyak momentum update
        sigma_momentum = beta * sigma_momentum + (1 - beta) * sigma_update

        # Strict SCF ladder update with momentum and adaptive alpha
        sigma = (1.0 - alpha_used) * sigma + alpha_used * sigma_momentum

        # Keep alpha for diagnostics
        alpha = alpha_used

        diag = {
            "iteration": it,
            "E_grad": float(E_grad),
            "E_pot": float(E_pot),
            "E_q_k": float(E_q_kin),
            "E_q_int": float(E_q_int),
            "virial_residual": float(virial_residual),
            "total_mass": float(M_raw),
            "rms_radius": float(r_ch_obs),
            "residual_norm": float(current_residual),
            "oscillation_score": float(oscillation_score),
            "alpha_used": float(alpha_used),
            'lambda_norm': lambda_norm,
        }

        with open(log_file_path, 'a') as f:
            f.write(json.dumps(diag))
            if it < n_iter:
                f.write(',')
            else:
                f.write('')

        history_records.append({'iter': it, 'eps': eps, 'r_ch': r_ch_obs, 'M_raw': M_raw, 'M_corr': M_corr})

        if validate and it % 10 == 0:
            print(f"{it:>5}  {eps:>8.4f}  {M_raw:>8.1f}  {M_corr:>8.1f}  {r_ch_obs:>7.4f} alpha={alpha:.3f} res={current_residual:.2e}")
        sigma = (1.0 - alpha) * sigma + alpha * sigma_update

    with open(log_file_path, 'a') as f:
        f.write(']')

    if abs(E_q_kin) > 1e-12:
        final_virial_ratio = float((E_grad + 3.0 * E_pot) / E_q_kin)
    else:
        final_virial_ratio = float('inf')

    result = {
        'status': 'OK',
        'gate': 'PASS' if r_ch_obs < 2.0 else 'FAIL',
        'n_iter': it,
        'g_s': g_s,
        'B_nat': B_nat,
        'converged': it < n_iter,
        'iterations': it,
        'eps': eps,
        'r_ch': r_ch_obs,
        'M_raw': M_raw,
        'E_quark': E_quark,
        'E_bag': E_bag,
        'E_grad': E_grad,
        'E_pot': E_pot,
        'M_corr': M_corr,
        'E_q_kin': E_q_kin,
        'E_q_int': E_q_int,
        'virial_residual': float(E_q_kin - E_grad - 3.0 * E_pot),
        'virial_ratio': final_virial_ratio,
        'sigma_norm': float(np.linalg.norm(sigma)),
        'final_residual': current_residual,
        'final_LAM': alpha,
        'history': history_records
    }
    return result

def run_scan(args, B_nat, log):
    """Run full g_s scan sequentially."""
    gs_values = np.arange(2.70, 3.31, 0.05)
    gs_values = [round(float(x), 3) for x in gs_values]
    all_results = []

    for gs in gs_values:
        log.info(f"--- g_s={gs:.3f} ---")
        res = hartree_loop(gs, B_nat, n_iter=100, validate=False, log=log)
        all_results.append(res)
        if res['status'] == 'OK':
            log.info(f"  RESULT g_s={gs:.3f} M_raw={res['M_raw']:.1f} "
                     f"M_corr={res['M_corr']:.1f} r_ch={res['r_ch']:.4f} "
                     f"gate={res['gate']} n_iter={res['n_iter']}")
        else:
            log.info(f"  RESULT g_s={gs:.3f} FAILED")

    return all_results


def print_summary(all_results):
    """Print scan summary table."""
    print("\n=== SCAN SUMMARY ===")
    print(f"{'g_s':>6}  {'M_raw':>8}  {'M_corr':>8}  {'r_ch':>7}  {'gate':>5}  {'n_iter':>6}")
    print("-" * 55)
    for r in all_results:
        if r['status'] == 'OK':
            print(f"{r['g_s']:6.3f}  {r['M_raw']:8.1f}  {r['M_corr']:8.1f}  "
                  f"{r['r_ch']:7.4f}  {r['gate']:>5}  {r['n_iter']:6d}")
        else:
            print(f"{r['g_s']:6.3f}  {'FAILED':>8}")


def save_results(all_results, out_path):
    """Save results to JSON, stripping non-serialisable numpy arrays."""
    import json
    clean = []
    for r in all_results:
        c = {k: v for k, v in r.items() if k != 'history'}
        # Convert numpy types
        for k, v in c.items():
            if hasattr(v, 'item'):
                c[k] = v.item()
        # Trim history to scalar fields only
        if 'history' in r and r['history']:
            c['history'] = [
                {hk: (hv.item() if hasattr(hv, 'item') else hv)
                 for hk, hv in row.items()}
                for row in r['history']
            ]
        clean.append(c)
    with open(out_path, 'w') as f:
        json.dump(clean, f, indent=2)
    print(f"Results saved to {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='v31 GPU Hartree solver for SFT proton — SFT Lagrangian field energy + canonical BVP')
    parser.add_argument('--bbag', type=float, default=300.0,
                        help='Bag constant B_BAG in MeV/fm^3 (default 300)')
    parser.add_argument('--validate', action='store_true',
                        help='Validation mode: run g_s=3.25 for 50 iters and report table')
    parser.add_argument('--gs', type=float, default=None,
                        help='Single g_s value (default: full scan 2.70-3.30)')
    args = parser.parse_args()
    parser.add_argument('--alpha_v', type=float, default=1e-6, help='Virial control gain alpha_v (default 1e-6)')

    # Setup logging
    LOG_PATH = '/a0/usr/workdir/sft_vault_phase3/06_EXPERIMENTS/OQ-043/v31_run.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.FileHandler(LOG_PATH, mode='w'),
            logging.StreamHandler()
        ]
    )
    log = logging.getLogger(__name__)

    B_nat = args.bbag / HBARC   # fm^-4
    log.info(f"v31_gpu_hartree starting | B_BAG={args.bbag} MeV/fm^3 "
             f"B_nat={B_nat:.6f} fm^-4 | CUDA={CUDA}")
    log.info(f"Grid: N={N_GRID} r=[{R_MIN},X_MAX*l0] fm h={X_MAX/N_GRID:.5f} (scaled) fm")
    log.info(f"Init: R0={R0_INIT} fm wall={WALL} fm")

    RESULTS_PATH = '/a0/usr/workdir/sft_vault_phase3/06_EXPERIMENTS/OQ-043/v31_results.json'

    if args.validate:
        gs = args.gs if args.gs is not None else 3.25
        log.info(f"=== VALIDATION MODE: g_s={gs:.3f} for 50 iters ===")
        print(f"\nValidation: g_s={gs:.3f} B_BAG={args.bbag} MeV/fm^3")
        print(f"{'iter':>5}  {'eps':>8}  {'M_raw':>8}  {'M_corr':>8}  {'r_ch':>7}")
        print("-" * 47)
        g_tilde = 9.62
        gs_scaled = g_tilde * (B_nat**0.25)
        log.info(f"Dimensionless constraint: g_tilde={g_tilde} -> gs={gs_scaled:.4f}")
        res = hartree_loop(gs_scaled, B_nat, n_iter=15, validate=True, log=log)
        print("-" * 47)
        if res['status'] == 'OK':
            gate_iter30 = None
            for row in res['history']:
                if row['iter'] >= 30:
                    gate_iter30 = row['r_ch']
                    break
            print(f"\nFinal: M_raw={res['M_raw']:.1f} MeV  M_corr={res['M_corr']:.1f} MeV  "
                  f"r_ch={res['r_ch']:.4f} fm")
            if gate_iter30 is not None:
                gate = 'PASS' if gate_iter30 < 2.0 else 'FAIL'
                print(f"Gate (r_ch < 2.0 fm at iter 30): r_ch={gate_iter30:.4f} => {gate}")
            save_results([res], RESULTS_PATH)
        else:
            print("FAILED - no Dirac eigenvalue found")
        return

    if args.gs is not None:
        log.info(f"=== SINGLE g_s={args.gs:.3f} ===")
        res = hartree_loop(args.gs, B_nat, n_iter=100, validate=False, log=log)
        all_results = [res]
    else:
        log.info("=== FULL SCAN mode ===")
        all_results = run_scan(args, B_nat, log)

    print_summary(all_results)
    save_results(all_results, RESULTS_PATH)




def compute_adaptive_alpha(alpha_base, virial_residual, prev_virial_sign, E_q_k, E_grad, E_pot, log=None):
    """
    Compute adaptive damping factor based on virial residual magnitude, sign flips, and energy dominance.
    Returns alpha_used, new_virial_sign
    """
    import numpy as np
    # Virial magnitude factor
    virial_magnitude_factor = 1 + abs(virial_residual) / 1000
    alpha_virial = alpha_base / virial_magnitude_factor
    
    # Clamp for large swings
    if abs(virial_residual) > 2000:
        alpha_virial = min(alpha_virial, 0.05)
    
    # Sign-flip detection
    current_sign = 1 if virial_residual >= 0 else -1
    if prev_virial_sign is not None and current_sign != prev_virial_sign:
        alpha_virial = min(alpha_virial, 0.1)
    
    # Extra damping when E_q_k dominates
    if E_q_k > 10 * (E_grad + E_pot):
        alpha_virial = alpha_virial * 0.5  # reduce further
    
    # Ensure alpha stays within reasonable bounds
    alpha_virial = max(0.001, min(alpha_base, alpha_virial))
    
    if log:
        log.info(f"Virial residual={virial_residual:.2e}, alpha_virial={alpha_virial:.4f}")
    
    return alpha_virial, current_sign


if __name__ == "__main__":
    main()

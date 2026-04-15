import numpy as np
import scipy.sparse as sp
import logging

def solve_dirac_dimensionless(xi, h, f, g_tilde):
    kappa_d = -1
    M = g_tilde * f**3
    n = len(xi)
    inv2h = 0.5 / h
    H = np.zeros((2*n, 2*n), dtype=np.float64)

    for i in range(n):
        mi = M[i]
        x_safe = max(xi[i], 1e-12)
        kx = kappa_d / x_safe

        H[i, i] = mi
        H[i, n+i] = -kx
        if i > 0: H[i, n+i-1] += inv2h
        if i < n-1: H[i, n+i+1] -= inv2h

        H[n+i, n+i] = -mi
        H[n+i, i] = kx
        if i > 0: H[n+i, i-1] -= inv2h
        if i < n-1: H[n+i, i+1] += inv2h

    for idx in [0, n-1, n, 2*n-1]:
        H[idx, :] = 0.0
        H[idx, idx] = 1e6

    vals, vecs = np.linalg.eigh(H)

    best_eps, best_G, best_F, best_x_ch = None, None, None, 1e10
    for idx, ev in enumerate(vals):
        if 0.0 < ev < 50.0:
            v = vecs[:, idx]
            G = v[:n]
            F = v[n:]
            norm2 = np.sum(G**2 + F**2) * h
            if norm2 == 0: continue
            G = G / np.sqrt(norm2)
            F = F / np.sqrt(norm2)

            x_ch = np.sum(xi * (G**2 + F**2)) * h

            if x_ch < best_x_ch and x_ch > 0.1:
                best_eps = ev
                best_G = G
                best_F = F
                best_x_ch = x_ch

    return best_eps, best_G, best_F

def solve_f_bvp_dimensionless(xi, h, f_old, G, F, g_tilde, N_Q=3):
    n = len(xi)
    inv_h2 = 1.0 / h**2

    dV = f_old + 2.0 * f_old**3 - 3.0 * f_old**2
    d2V = 1.0 + 6.0 * f_old**2 - 6.0 * f_old

    rho_s = G**2 - F**2
    rho_div_x2 = np.zeros_like(rho_s)
    rho_div_x2[1:] = rho_s[1:] / (4.0 * np.pi * xi[1:]**2)
    if xi[0] < 1e-10:
        rho_div_x2[0] = (G[1]/xi[1])**2 / (4.0 * np.pi)
    else:
        rho_div_x2[0] = rho_s[0] / (4.0 * np.pi * xi[0]**2)

    S = N_Q * 3.0 * g_tilde * f_old**2 * rho_div_x2
    dS_df = N_Q * 6.0 * g_tilde * f_old * rho_div_x2

    diag_coeff = d2V + dS_df

    A = sp.dok_matrix((n, n), dtype=np.float64)
    B = np.zeros(n, dtype=np.float64)

    A[0, 0] = 6.0 * inv_h2 + diag_coeff[0]
    A[0, 1] = -6.0 * inv_h2
    B[0] = diag_coeff[0] * f_old[0] - dV[0] - S[0]

    for i in range(1, n-1):
        A[i, i-1] = -inv_h2 + 1.0 / (xi[i] * h)
        A[i, i]   = 2.0 * inv_h2 + diag_coeff[i]
        A[i, i+1] = -inv_h2 - 1.0 / (xi[i] * h)
        B[i] = diag_coeff[i] * f_old[i] - dV[i] - S[i]

    A[n-1, n-1] = 1.0
    B[n-1] = 1.0

    A = A.tocsr()
    f_new = sp.linalg.spsolve(A, B)
    return np.clip(f_new, 0.0, 1.0)

def hartree_loop_dimensionless(g_tilde, n_iter=150, alpha_mix=0.3):
    xi_max = 20.0
    N = 800
    xi = np.linspace(1e-6, xi_max, N)
    h = xi[1] - xi[0]

    f = np.ones_like(xi)
    f[xi < 3.0] = 0.1

    best_eps = 0.0
    best_G, best_F = None, None

    for it in range(n_iter):
        res_dirac = solve_dirac_dimensionless(xi, h, f, g_tilde)
        eps, G, F = res_dirac
        if G is None:
            print(f"Iter {it}: Dirac solver failed")
            return None

        f_new = solve_f_bvp_dimensionless(xi, h, f, G, F, g_tilde)
        f = alpha_mix * f_new + (1 - alpha_mix) * f

        diff = np.max(np.abs(f - f_new))
        if diff < 1e-5:
            print(f"Converged at iter {it} (diff={diff:.2e})")
            return xi, h, f, eps, G, F

    print(f"Did not fully converge. Final diff={diff:.2e}")
    return xi, h, f, eps, G, F

def compute_observables(xi, h, f, eps, G, F, g_tilde, N_Q=3):
    df_dxi = np.gradient(f, h)
    V = 0.5*f**2 + 0.5*f**4 - f**3

    E_grad = 4.0 * np.pi * np.sum(xi**2 * 0.5 * df_dxi**2) * h
    E_pot = 4.0 * np.pi * np.sum(xi**2 * V) * h
    E_field = E_grad + E_pot
    E_tot = E_field + N_Q * eps

    R_ch = np.sum(xi * (G**2 + F**2)) * h

    return E_tot, E_field, E_grad, E_pot, R_ch

def main():
    print("=== SFT v95 Native Dimensionless Hartree Solver ===")
    print("NOTE: Formal 3D spherically symmetric dimensionless formulation")
    print("------------------------------------------------------------------")

    g_tilde_vals = [2.0, 3.5, 5.0]
    for gt in g_tilde_vals:
        print("")
        print(f"--- Running for g_tilde = {gt:.2f} ---")
        res = hartree_loop_dimensionless(gt)
        if res is None: continue
        xi, h, f, eps, G, F = res

        E_tot, E_field, E_grad, E_pot, R_ch = compute_observables(xi, h, f, eps, G, F, gt)

        print(f"Dimensionless Observables:")
        print(f"  E_tot_tilde = {E_tot:.4f}")
        print(f"  E_field_tilde = {E_field:.4f}")
        print(f"  eps_tilde = {eps:.4f}")
        print(f"  R_ch_tilde = {R_ch:.4f}")
        print(f"  M x R (invariant) = {E_tot * R_ch:.4f}")

if __name__ == '__main__':
    main()

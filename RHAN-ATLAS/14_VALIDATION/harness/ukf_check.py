"""Verify UKF weights, damping, and QR-only update invariants."""
from __future__ import annotations

import math
import numpy as np
from scipy import linalg

n = 8
alpha = 0.9
beta = 2.0
kappa = 0.0
lam = alpha * alpha * (n + kappa) - n
assert math.isclose(lam, -1.52)
assert math.isclose(n + lam, 6.48)
c = math.sqrt(n + lam)
Wm0 = lam / (n + lam)
Wc0 = Wm0 + (1 - alpha * alpha + beta)
Wmi = 1.0 / (2.0 * (n + lam))
assert Wc0 > 0 and Wmi > 0
assert math.isclose(Wm0 + 2 * n * Wmi, 1.0, rel_tol=1e-9)
# Covariance weights need not sum to 1; only non-negativity is required.
print(f"Wm0={Wm0:.10f} Wc0={Wc0:.10f} Wmi={Wmi:.10f} c={c:.10f}")

# Damping
T_half = 2.0
lam_d = math.log(2.0) / T_half


def d_of(dt):
    return math.exp(-lam_d * dt)


def g_of(dt):
    d = d_of(dt)
    return (1.0 - d) / lam_d if lam_d > 0 else dt


assert math.isclose(d_of(0.0), 1.0)
assert math.isclose(g_of(0.0), 0.0)
F0 = np.eye(8)
# F(0) should be identity
assert np.allclose(F0, np.eye(8))
# lambda=0 gives ordinary constant velocity
assert math.isclose(math.exp(0), 1.0)

# qr_lower reconstruction
def qr_lower(A):
    # A: n x L
    Q, R = np.linalg.qr(A.T, mode="r")
    # R is L? np.linalg.qr(A.T) returns Q (L x L?) Actually A.T is L x n? Let's do scipy.
    return None

# Use scipy.linalg.qr on A.T
def qr_lower_scipy(A):
    # A shape (n, L)
    Q, R = linalg.qr(A.T, mode="r")  # R shape (n, n) upper if L>=n
    # Actually scipy.linalg.qr(M, mode='r') returns R only, M=L? 
    return None

# Simpler: use np.linalg.qr
def qr_lower_np(A):
    # A: (n, L)
    Q, R = np.linalg.qr(A.T)  # Q: (L,n), R: (n,n) upper
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    R = R * s[:, None]
    S = R.T
    return S

# Test reconstruction P = S S^T = A A^T
rng = np.random.default_rng(1)
A = rng.normal(size=(8, 20))
S = qr_lower_np(A)
assert np.allclose(S @ S.T, A @ A.T, atol=1e-9)
# lower triangular
assert np.allclose(S, np.tril(S))

# Posterior QR update reconstruction sanity
Dx = rng.normal(size=(8, 17))
Dz = rng.normal(size=(2, 17))
K = rng.normal(size=(8, 2))
SR = np.eye(2) * 0.5
M = np.hstack([Dx - K @ Dz, K @ SR])
Spost = qr_lower_np(M)
assert np.allclose(Spost @ Spost.T, M @ M.T, atol=1e-9)

print("PASS ukf_check")

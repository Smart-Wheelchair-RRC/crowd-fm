import numpy as np
import scipy.special
import torch


def _bernstein_basis(n, tmin, tmax, t_actual):
    diff = tmax - tmin
    t = (t_actual - tmin) / diff

    k = np.arange(n + 1)
    binomial_coeffs = scipy.special.binom(n, k)

    T, K = np.meshgrid(t, k, indexing="ij")
    BINOMIAL = np.broadcast_to(binomial_coeffs, T.shape)

    P = BINOMIAL * ((1 - T) ** (n - K)) * (T**K)

    Pdot = np.zeros_like(P)
    for i in range(n + 1):
        if i > 0:
            Pdot[:, i] += binomial_coeffs[i] * i * ((1 - t) ** (n - i)) * (t ** (i - 1))
        if i < n:
            Pdot[:, i] -= (
                binomial_coeffs[i] * (n - i) * ((1 - t) ** (n - i - 1)) * (t**i)
            )
    Pdot /= diff

    Pddot = np.zeros_like(P)
    for i in range(n + 1):
        Pddot[:, i] = _second_deriv_term(n, i, t, binomial_coeffs[i])
    Pddot /= diff**2

    return P, Pdot, Pddot


def _second_deriv_term(n, k, t, binom_coeff):
    if k == 0:
        return binom_coeff * n * (n - 1) * ((1 - t) ** (n - 2))
    elif k == 1:
        return binom_coeff * (
            2 * (1 - t) ** (n - 2) - n * (n - 1) * t * (1 - t) ** (n - 3)
        )
    elif k == n - 1:
        return binom_coeff * (
            n * (n - 1) * t ** (n - 3) * (1 - t) - 2 * (n - 1) * t ** (n - 2)
        )
    elif k == n:
        return binom_coeff * n * (n - 1) * t ** (n - 2)
    else:
        term1 = k * (k - 1) * ((1 - t) ** (n - k)) * (t ** (k - 2))
        term2 = -2 * k * (n - k) * ((1 - t) ** (n - k - 1)) * (t ** (k - 1))
        term3 = (n - k) * (n - k - 1) * ((1 - t) ** (n - k - 2)) * (t**k)
        return binom_coeff * (term1 + term2 + term3)


def bernstein(t_fin=5, num=50, device="cpu"):
    tot_time = np.linspace(0, t_fin, num)
    P, Pdot, Pddot = _bernstein_basis(n=10, tmin=0, tmax=t_fin, t_actual=tot_time)
    P, Pdot, Pddot = (
        torch.from_numpy(P).float().to(device=device),
        torch.from_numpy(Pdot).float().to(device=device),
        torch.from_numpy(Pddot).float().to(device=device),
    )
    return P, Pdot, Pddot

import numpy as np


def gravity_two_body(r_N, mu):
    """Point-mass gravitational acceleration g_N [m/s^2], inertial frame.

    r_N: position from the Earth's centre [m], shape (3,)
    mu:  gravitational parameter [m^3/s^2]
    """
    r_N = np.asarray(r_N, dtype=float)
    if r_N.shape != (3,):
        raise ValueError("r_N must have shape (3,)")
    r = np.linalg.norm(r_N)
    if not np.isfinite(r) or r == 0.0:
        raise ValueError("r_N must be finite and non-zero")
    return -mu * r_N / r**3
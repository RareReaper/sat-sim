import numpy as np
from rotations.basic_rotations import skew
from rotations.quat_kinematics import quat_derivative
from rotations.quaternion_functions import normalize, quat2dcm


def check_inertia(inertia_B):
    """Call one time, before the simulation starts."""
    J = np.asarray(inertia_B, dtype=float)
    if J.shape != (3, 3) or not np.allclose(J, J.T):
        raise ValueError("inertia must be a symmetric 3x3 matrix")
    if np.linalg.eigvalsh(J).min() <= 0.0:
        raise ValueError("inertia must be positive definite")
    return J


def state_derivative(state, loads, inertia_B, g_N):
    """d/dt of [r_N, v_N, q_BN, omega_BN_B, mass]."""
    g_N = np.asarray(g_N, dtype=float)
    if g_N.shape != (3,):
        raise ValueError("g_N must have shape (3,)")

    omega = np.asarray(state.omega_BN_B, dtype=float)
    q = np.asarray(normalize(state.q_BN), dtype=float)  # RK4 stages drift from unit norm
    C_BN = np.asarray(quat2dcm(q))

    r_dot = state.v_N
    v_dot = C_BN.T @ loads.force_B / state.mass + g_N
    q_dot = quat_derivative(q, omega)
    omega_dot = np.linalg.solve(
        inertia_B, loads.torque_B - skew(omega) @ (inertia_B @ omega))

    y_dot = np.concatenate((r_dot, v_dot, q_dot, omega_dot, [loads.mass_rate]))
    if not np.all(np.isfinite(y_dot)):
        raise FloatingPointError("non-finite state derivative")
    return y_dot
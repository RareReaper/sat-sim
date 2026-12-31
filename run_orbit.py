import numpy as np
from interfaces import State
from sim_core import simulate
from rotations.quaternion_functions import quat2dcm

MU = 3.986004418e14
R = 6378137.0 + 650e3
V = np.sqrt(MU / R)
T = 2 * np.pi * np.sqrt(R**3 / MU)
J = np.diag([1.0, 2.0, 3.0])


def start(omega):
    return State(t=0.0, r_N=[R, 0, 0], v_N=[0, V, 0], q_BN=[1, 0, 0, 0],
                 omega_BN_B=omega, mass=10.0)


def position_error(h):
    s0 = start([0.0, 0.0, 0.0])
    t, y = simulate(s0, J, MU, T, h)
    return np.linalg.norm(y[-1, 0:3] - s0.r_N)


print("speed m/s", V, " period s", T)
e1, e2 = position_error(60.0), position_error(30.0)
print("position error m: h=60", e1, " h=30", e2, " ratio", e1 / e2)

t, y = simulate(start([0.1, 0.2, 0.3]), J, MU, T, 0.1)
r, v, q, w = y[:, 0:3], y[:, 3:6], y[:, 6:10], y[:, 10:13]
E = 0.5 * np.sum(v**2, axis=1) - MU / np.linalg.norm(r, axis=1)
h_orb = np.cross(r, v)
Trot = 0.5 * np.sum(w * (w @ J), axis=1)
H_N = np.array([quat2dcm(qk).T @ J @ wk for qk, wk in zip(q, w)])
print("return error m", np.linalg.norm(r[-1] - r[0]))
print("orbit energy rel drift", np.max(np.abs(E / E[0] - 1)))
print("orbit momentum rel drift", np.max(np.linalg.norm(h_orb - h_orb[0], axis=1)) / np.linalg.norm(h_orb[0]))
print("rot energy rel drift", np.max(np.abs(Trot / Trot[0] - 1)))
print("rot momentum (N) rel drift", np.max(np.linalg.norm(H_N - H_N[0], axis=1)) / np.linalg.norm(H_N[0]))
print("body rate change rad/s", np.max(np.abs(w - w[0]), axis=0))

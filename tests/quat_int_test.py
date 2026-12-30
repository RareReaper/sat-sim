from integrators import integrate
from rotations.quaternion_functions import normalize,multiply,axisangle2quat
from rotations.quat_kinematics import quat_derivative
import numpy as np


def run(w, tf, h):
    w = np.array(w, dtype=float)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])

    def f(t, q):
        return np.array(quat_derivative(q, w))

    t, q_num = integrate(f, 0.0, q0, tf, h,
                         post_step=lambda q: np.array(normalize(q)))

    rate = np.linalg.norm(w)
    q_exact = np.array([multiply(q0, axisangle2quat(w, rate * tk)) for tk in t])

    return q_num[-1], np.max(np.abs(q_num - q_exact))


q_end, err = run([0, 0, np.pi / 2], tf=1.0, h=0.01)
print("final q:", np.round(q_end, 6), "max error:", err)

_, e1 = run([0.1, 0.2, 0.3], tf=10.0, h=0.1)
_, e2 = run([0.1, 0.2, 0.3], tf=10.0, h=0.05)
print("h=0.1:", e1, " h=0.05:", e2, " ratio:", e1 / e2)
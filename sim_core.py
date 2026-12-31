import numpy as np

from gravity_two_body import gravity_two_body
from integrators import integrate
from interfaces import Loads, State
from rigid_6dof import check_inertia, state_derivative

IDX_Q = slice(6, 10)


def no_loads(state):
    return Loads.zero()


def normalise_quaternion(y):
    y = np.array(y, dtype=float)
    y[IDX_Q] /= np.linalg.norm(y[IDX_Q])
    return y


def simulate(state0, inertia_B, mu, tf, h, loads_fn=no_loads):
    """Propagate from state0.t to tf. Returns t (n,) and y (n, 14)."""
    if h <= 0.0 or tf <= state0.t:
        raise ValueError("h must be positive and tf must be after state0.t")
    inertia_B = check_inertia(inertia_B)

    def f(t, y):
        state = State.from_vector(t, y)
        g_N = gravity_two_body(state.r_N, mu)
        return state_derivative(state, loads_fn(state), inertia_B, g_N)

    return integrate(f, state0.t, state0.to_vector(), tf, h,
                     post_step=normalise_quaternion)
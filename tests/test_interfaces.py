from dataclasses import FrozenInstanceError

import numpy as np
import pytest # type: ignore

from interfaces import STATE_SIZE, Loads, State


def state_args(**changes):
    args = dict(
        t=1.5,
        r_N=[7000e3, 1.0, 2.0],
        v_N=[3.0, 7500.0, 4.0],
        q_BN=[0.5, -0.5, 0.5, -0.5],
        omega_BN_B=[0.1, 0.2, 0.3],
        mass=320.0,
    )
    args.update(changes)
    return args


def test_state_round_trip():
    s = State(**state_args())
    y = s.to_vector()
    assert y.shape == (STATE_SIZE,)
    s2 = State.from_vector(s.t, y)
    for name in ("t", "r_N", "v_N", "q_BN", "omega_BN_B", "mass"):
        assert np.array_equal(getattr(s, name), getattr(s2, name)), name


@pytest.mark.parametrize("changes", [
    {"r_N": [1.0, 2.0]},
    {"v_N": [np.nan, 0.0, 0.0]},
    {"t": np.inf},
    {"q_BN": [0.0, 0.0, 0.0, 0.0]},
    {"mass": 0.0},
])
def test_state_rejects_bad_input(changes):
    with pytest.raises(ValueError):
        State(**state_args(**changes))


def test_from_vector_rejects_wrong_length():
    with pytest.raises(ValueError):
        State.from_vector(0.0, np.ones(STATE_SIZE - 1))


def test_non_unit_quaternion_is_accepted():
    s = State(**state_args(q_BN=[2.0, 0.0, 0.0, 0.0]))
    assert s.q_BN[0] == 2.0


def test_state_is_independent_and_read_only():
    r = np.array([1.0, 2.0, 3.0])
    s = State(**state_args(r_N=r))
    r[0] = 99.0
    y = s.to_vector()
    y[1] = 99.0
    assert np.array_equal(s.r_N, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        s.r_N[0] = 5.0
    with pytest.raises(FrozenInstanceError):
        s.mass = 1.0


def test_loads_sum():
    a = Loads(force_B=[1, 2, 3], torque_B=[4, 5, 6], mass_rate=-0.5)
    total = Loads.zero() + a + a
    assert np.array_equal(total.force_B, [2, 4, 6])
    assert np.array_equal(total.torque_B, [8, 10, 12])
    assert total.mass_rate == -1.0


def test_loads_rejects_bad_input():
    with pytest.raises(ValueError):
        Loads(force_B=[0, 0, 0], torque_B=[0, 0, 0], mass_rate=0.1)
    with pytest.raises(TypeError):
        Loads.zero() + 1
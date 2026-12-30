import numpy as np
from dataclasses import dataclass

IDX_R = slice(0,3)
IDX_V = slice(3, 6)
IDX_Q = slice(6, 10)
IDX_W = slice(10, 13)
IDX_M = 13
STATE_SIZE = 14

#Helper Functions
def _vector(value,n,name):
    a = np.array(value, dtype=float)
    if a.shape !=(n,):
        raise ValueError(f"{name}: shape must be ({n},), got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: all elements must be finite, got {a}")

    a.setflags(write=False)
    return a

def _scalar(value, name):
    a = float(value)
    if not np.isfinite(a):
        raise ValueError(f"{name}: value must be finite, got {a}")
    return a

# N is the Inertial Frame (ECI)
# B is the Body Frame
@dataclass(frozen=True, eq=False, kw_only=True)
class State:
    """Class for storing the state of the vehicle at any particular instant"""
    t: float # s
    r_N: np.ndarray # m, ECI, shape(3,)
    v_N: np.ndarray # m/s, ECI, shape(3,)
    q_BN: np.ndarray # Scalar First, N to B, shape(4,)
    omega_BN_B: np.ndarray # rad/s, in B, shape(3,)
    mass: float # kg

    def __post_init__(self):
        object.__setattr__(self,"t",_scalar(self.t,"t"))
        object.__setattr__(self,"r_N",_vector(self.r_N,3,"r_N"))
        object.__setattr__(self,"v_N",_vector(self.v_N,3,"v_N"))
        object.__setattr__(self,"q_BN",_vector(self.q_BN,4,"q_BN"))
        object.__setattr__(self,"omega_BN_B",_vector(self.omega_BN_B,3,"omega_BN_B"))
        object.__setattr__(self,"mass",_scalar(self.mass,"mass"))

        if np.linalg.norm(self.q_BN) == 0:
            raise ValueError("Norm of Quaternion should be non-zero")
        if self.mass <= 0:
            raise ValueError("Mass should be Positive Value")


    def to_vector(self):
        y = np.zeros(STATE_SIZE)
        y[IDX_R] = self.r_N
        y[IDX_V] = self.v_N
        y[IDX_Q] = self.q_BN
        y[IDX_W] = self.omega_BN_B
        y[IDX_M] = self.mass

        return y

    @classmethod
    def from_vector(cls,t,y):
        y=np.asarray(y,dtype=float)
        if y.shape != (STATE_SIZE,):
            raise ValueError("Invalid State")
        return cls(t=t,r_N=y[IDX_R], v_N=y[IDX_V],q_BN=y[IDX_Q], omega_BN_B=y[IDX_W],mass=y[IDX_M])

@dataclass(frozen=True, eq=False, kw_only=True)
class Loads:
    force_B: np.ndarray # N, in B, (3,)
    torque_B: np.ndarray # Nm, in B, abt COM
    mass_rate: float # kg/s

    def __post_init__(self):
        object.__setattr__(self,"force_B",_vector(self.force_B,3,"force_B"))
        object.__setattr__(self,"torque_B",_vector(self.torque_B,3,"torque_B"))
        object.__setattr__(self,"mass_rate",_scalar(self.mass_rate,"mass_rate"))

        if self.mass_rate > 0:
            raise ValueError("Mass Rate cannot be positive")

    @classmethod 
    def zero(cls):
        return cls(force_B=[0,0,0],torque_B=[0,0,0],mass_rate=0)

    def __add__(self, other):
        if not isinstance(other, Loads):
            return NotImplemented
        return Loads(
            force_B=self.force_B + other.force_B,
            torque_B=self.torque_B + other.torque_B,
            mass_rate=self.mass_rate + other.mass_rate,
        )


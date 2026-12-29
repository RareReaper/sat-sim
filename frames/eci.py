from rotations.basic_rotations import rot3,skew
import numpy as np

#WGS 84 Earth Rotation Rate
omega = 7.292115 * 10**-5
omega_v = np.array([0,0,omega])


def ecef2eci(r_E, v_E, theta):
    r_E = np.array(r_E)
    v_E = np.array(v_E)

    C_EI = rot3(theta)

    r_I = np.transpose(C_EI) @ r_E

    v_I = np.transpose(C_EI) @ v_E + skew(omega_v) @ r_I

    return r_I, v_I

def eci2ecef(r_I, v_I, theta):
    r_I = np.array(r_I)
    v_I = np.array(v_I)

    C_EI = rot3(theta)

    r_E = C_EI @ r_I

    v_E = C_EI @ (v_I - skew(omega_v) @ r_I)

    return r_E, v_E

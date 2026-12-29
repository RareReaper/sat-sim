from geodetic import ecef2geodetic
from rotations.basic_rotations import rot1,rot2,rot3

pi = 3.14159265359

def ecef2ned(r_E, v_E, r_E0):
    lat0,lon0,h0 = ecef2geodetic(r_E0)
    C_1 = rot1(pi/2-lat0)
    C_3 = rot3(pi/2+lon0)

    r_ENU = C_1 @ C_3 @ (r_E - r_E0)
    v_ENU = C_1 @ C_3 @ v_E

    r_NED = rot1(pi) @ rot3(pi/2) @ r_ENU
    v_NED = rot1(pi) @ rot3(pi/2) @ v_ENU

    return r_NED, v_NED


def ned2ecef(r_NED, v_NED, r_E0):
    lat0, lon0, h0 = ecef2geodetic(r_E0)
    C_3 = rot3(-(pi/2+lon0))
    C_1 = rot1(-(pi/2-lat0))

    r_E = C_3 @ C_1 @ rot1(pi) @ rot3(pi/2) @ r_NED + r_E0
    v_E = C_3 @ C_1 @ rot1(pi) @ rot3(pi/2) @ v_NED
    return r_E, v_E



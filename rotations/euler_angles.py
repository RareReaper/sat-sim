from math import asin, atan2
from rotations.basic_rotations import rot1,rot2,rot3
from numpy import clip

# DCM is just cascading rotations about axes in correct order
def euler321_to_dcm(yaw,pitch,roll):
    C_out = rot1(roll)@rot2(pitch)@rot3(yaw)
    return C_out

def dcm2euler321(dcm):
    dcm02 = clip(dcm[0][2], -1, 1)
    theta = -asin(dcm02)
    zi = atan2(dcm[0][1], dcm[0][0])
    phi = atan2(dcm[1][2], dcm[2][2])

    if abs(dcm[0][2]) > 1 - 1e-9:
        phi = 0
        zi = atan2(-dcm[1][0],dcm[1][1])

    return [zi,theta,phi]
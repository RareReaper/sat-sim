# Basic tests for the rotations library.
# Put this file in the same folder as your modules. Run: python test_rotations.py
import numpy as np
from rotations.basic_rotations import rot1, rot2, rot3, skew
from rotations.quaternion_functions import (normalize, conjugate, multiply, quat2dcm,
                                  dcm2quat, quat_error, axisangle2quat)
from rotations.euler_angles import euler321_to_dcm, dcm2euler321
from rotations.quat_kinematics import quat_derivative
 
 
def check(name, got, want):
    ok = np.allclose(got, want, atol=1e-9)
    print("PASS" if ok else "FAIL", name)
    if not ok:
        print("   got: ", got, "\n   want:", want)
 
 
I3 = np.eye(3)
IQ = [1, 0, 0, 0]
a = 0.3
v, u = np.array([1.0, 2.0, 3.0]), np.array([-2.0, 0.5, 1.0])
p = normalize([0.9, 0.1, -0.2, 0.3])
q = normalize([0.5, -0.4, 0.3, 0.2])
 
# basic_rotations
for R in (rot1, rot2, rot3):
    check(R.__name__ + " orthogonal", R(a).T @ R(a), I3)
    check(R.__name__ + " det = 1", np.linalg.det(R(a)), 1)
check("rot3 90 deg", rot3(np.pi / 2) @ [1, 0, 0], [0, -1, 0])
check("skew", skew(v) @ u, np.cross(v, u))
 
# quaternion_functions
check("normalize", np.linalg.norm(q), 1)
check("conjugate", multiply(q, conjugate(q)), IQ)
check("multiply i*j = k", multiply([0, 1, 0, 0], [0, 0, 1, 0]), [0, 0, 0, 1])
check("multiply vs DCM order", quat2dcm(multiply(p, q)), quat2dcm(q) @ quat2dcm(p))
check("quat2dcm vs rot3", quat2dcm(axisangle2quat([0, 0, 1], a)), rot3(a))
check("axisangle2quat vs rot1", quat2dcm(axisangle2quat([2, 0, 0], a)), rot1(a))
check("dcm2quat round trip", dcm2quat(quat2dcm(q)), q)
for R in (rot1, rot2, rot3):
    check("dcm2quat 180 deg " + R.__name__, quat2dcm(dcm2quat(R(np.pi))), R(np.pi))
check("quat_error zero", quat_error(q, q), IQ)
check("quat_error known", quat_error(multiply(q, p), q), p)
 
# euler_angles
C = euler321_to_dcm(0.3, 0.2, 0.1)
check("euler321_to_dcm yaw only", euler321_to_dcm(a, 0, 0), rot3(a))
check("euler round trip", dcm2euler321(C), [0.3, 0.2, 0.1])
for pitch in (np.pi / 2, -np.pi / 2):
    C = euler321_to_dcm(0.3, pitch, 0.1)
    check("gimbal lock %+.2f" % pitch, euler321_to_dcm(*dcm2euler321(C)), C)
 
# kinematics
check("quat_derivative", quat_derivative(IQ, [0, 0, 1]), [0, 0, 0, 0.5])
 
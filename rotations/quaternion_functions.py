import numpy as np
from numpy.linalg import norm
from math import sqrt,cos,sin

# Quaternion Convention: Scalar First

# Quaternion Normalize
# q_hat = q / sqrt(q0² + q1² + q2² + q3²)
def normalize(q):
    q = np.array(q)
    q_hat = q / norm(q)
    return q_hat

# Quaternion Conjugate
# q* = [q0, −qv]
def conjugate(q):
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
    return q_conj

# Quaternion Multiply
# p ⊗ q = [p0·q0 − p1·q1 − p2·q2 − p3·q3, p0·q1 + p1·q0 + p2·q3 − p3·q2, p0·q2 − p1·q3 + p2·q0 + p3·q1, p0·q3 + p1·q2 − p2·q1 + p3·q0]
def multiply(p,q):
    r0 = p[0]*q[0] - p[1]*q[1] - p[2]*q[2] - p[3]*q[3]
    r1 = p[0]*q[1] + p[1]*q[0] + p[2]*q[3] - p[3]*q[2]
    r2 = p[0]*q[2] - p[1]*q[3] + p[2]*q[0] + p[3]*q[1]
    r3 = p[0]*q[3] + p[1]*q[2] - p[2]*q[1] + p[3]*q[0]
    r = np.array([r0,r1,r2,r3])
    return r 

# Quaternion to DCM
''' 
C11 = q0² + q1² − q2² − q3²    C12 = 2(q1q2 + q0q3)           C13 = 2(q1q3 − q0q2)
C21 = 2(q1q2 − q0q3)           C22 = q0² − q1² + q2² − q3²    C23 = 2(q2q3 + q0q1)
C31 = 2(q1q3 + q0q2)           C32 = 2(q2q3 − q0q1)           C33 = q0² − q1² − q2² + q3²
'''

def quat2dcm(q):
    c11 = q[0]**2 + q[1]**2 - q[2]**2 -q[3]**2
    c12 = 2 * (q[1]*q[2] + q[0]*q[3])
    c13 = 2 * (q[1]*q[3]-q[0]*q[2])
    c21 = 2 * (q[1]*q[2] - q[0]*q[3])
    c22 = q[0]**2 - q[1]**2 + q[2]**2 - q[3]**2
    c23 = 2 * (q[2]*q[3]+q[0]*q[1])
    c31 = 2 * (q[1]*q[3]+q[0]*q[2])
    c32 = 2 * (q[2]*q[3] - q[0]*q[1])
    c33 = q[0]**2 - q[1]**2 - q[2]**2 + q[3]**2

    dcm_out = np.array([[c11,c12,c13],[c21,c22,c23],[c31,c32,c33]])
    return dcm_out


'''
1)  4q0² = 1 + T           4q1² = 1 + 2C11 − T
    4q2² = 1 + 2C22 − T    4q3² = 1 + 2C33 − T

2)  take the largest, use its positive square root

3)  q0q1 = (C23 − C32)/4    q2q3 = (C23 + C32)/4
    q0q2 = (C31 − C13)/4    q3q1 = (C31 + C13)/4
    q0q3 = (C12 − C21)/4    q1q2 = (C12 + C21)/4

4)  if q0 < 0, then q = −q
'''
def dcm2quat(dcm):
    T = dcm[0][0] + dcm[1][1] + dcm[2][2]

    K = np.array([[1+T, dcm[1][2]-dcm[2][1], dcm[2][0]-dcm[0][2], dcm[0][1]-dcm[1][0]],
                  [dcm[1][2]-dcm[2][1], 1 + 2*dcm[0][0] - T, dcm[0][1]+dcm[1][0], dcm[2][0]+dcm[0][2]],
                  [dcm[2][0]-dcm[0][2], dcm[0][1]+dcm[1][0], 1 + 2*dcm[1][1] - T, dcm[1][2]+dcm[2][1]],
                  [dcm[0][1]-dcm[1][0], dcm[2][0]+dcm[0][2], dcm[1][2]+dcm[2][1], 1 + 2*dcm[2][2] - T]])

    k = np.argmax(np.diag(K))

    q_out = K[k][:] / (2 * sqrt(K[k][k]))
    if q_out[0]<0:
        q_out = -1 * q_out
    
    return q_out


# Quaternion Error
def quat_error(b, r):
    e = multiply(conjugate(r), b)
    if e[0]<0:
        e = -1 * e
    return e


# Axis Angle to Quaternion 
def axisangle2quat(e,phi):
    e = np.array(e)
    if norm(e) == 0:
        raise ValueError("Magnitude of E must not be zero")
    e_hat = e / norm(e)

    q_out = np.array([cos(phi/2),e_hat[0]*sin(phi/2),e_hat[1]*sin(phi/2),e_hat[2]*sin(phi/2)])
    return q_out
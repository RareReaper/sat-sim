from rotations.quaternion_functions import multiply
import numpy as np

def quat_derivative(q_BN, omega):
    q_BN = np.array(q_BN)
    omega = np.array([0,omega[0],omega[1],omega[2]])
    
    q_dot = 0.5 * multiply(q_BN, omega)
    
    return q_dot
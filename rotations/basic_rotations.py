import numpy as np
from math import cos, sin

#Basic Rotations about Origin Axes 1,2,3. Returns corresponding DCM
def rot1(a):
    out = np.array([[1,0,0],[0,cos(a),sin(a)], [0,-sin(a),cos(a)]]);
    return out

def rot2(a):
    out = np.array([[cos(a),0,-sin(a)],[0,1,0], [sin(a),0,cos(a)]]);
    return out

def rot3(a):
    out = np.array([[cos(a),sin(a),0],[-sin(a),cos(a),0], [0,0,1]]);
    return out

# Skew Matrix Function 
# [v×] = [  0   −v3   v2 ]
#        [  v3   0   −v1 ]
#        [ −v2   v1   0  ]
# [v×] u = v × u
# v is a 3 element vector
def skew(v):
    out = np.array([[0,-v[2],v[1]],[v[2],0,-v[0]], [-v[1],v[0],0]])
    return out
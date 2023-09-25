import numpy as np
from scipy.special import comb

def pyBernstein(degree, t):
    B = np.empty(degree + 1).astype(float)
    for i in range(len(B)):
        B[i] = comb(degree, i)*(t**i)*(1.0 - t)**(degree - i)
    return B


def deviationCausedHighest(cp_deviation, rad, width):
    if (cp_deviation <= 0.):
        return 0.
    num_CPs = 4
    t = 0.5
    outer_CPs = np.empty((num_CPs, 2)).astype(float)
    outer_CPs[0, :] = [0., width/2]
    outer_CPs[1, :] = [rad*cp_deviation, width/2 - width/3]
    outer_CPs[2, :] = [rad*cp_deviation, width/2 - width/3*2]
    outer_CPs[3, :] = [0., -width/2]

    b = pyBernstein(num_CPs - 1, t)
    eval_pnt = b @ outer_CPs
    return eval_pnt[0]
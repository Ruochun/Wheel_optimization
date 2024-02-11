
#
# =============================================================================
# Authors: RZ
# =============================================================================

import subprocess as sp
import numpy as np
import time
import math
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt import dump, load
import scipy.io as sio
import random
from functools import partial

import utils

wheels_to_gen = [[0.02833, 1.00000, -0.28766, 0.04622, 0.01207, 30.00000, 0.10330, 0.10771, 5.00000, 6.25000, 1.39333, 9.81000, 0.40000], 
[0.00333, 1.00000, -0.22185, 0.04331, 0.01094, 32.00000, 0.10390, 0.10300, 10.00000, 6.25000, 1.12102, 9.81000, 0.40000], 
[0.00054, 1.00000, -0.26692, 0.04058, 0.01061, 31.00000, 0.10616, 0.10528, 15.00000, 6.25000, 1.11775, 9.81000, 0.40000]]

# names = ["new_lab_wheel_5deg_omega0.4.obj",
# "new_lab_wheel_5deg_omega0.8.obj",
# "new_lab_wheel_5deg_omega1.6.obj",
# "new_lab_wheel_10deg_omega0.4.obj",
# "new_lab_wheel_10deg_omega0.8.obj",
# "new_lab_wheel_10deg_omega1.6.obj",
# "new_lab_wheel_15deg_omega0.4.obj",
# "new_lab_wheel_15deg_omega0.8.obj",
# "new_lab_wheel_15deg_omega1.6.obj"]

names = ["new_lab_wheel_5deg.obj",
"new_lab_wheel_10deg.obj",
"new_lab_wheel_15deg.obj"]

def f(x, name):
    result = sp.run(["python3", "-B", "gen_wheel.py",
                    "-a", str(x[0]),  # amp
                     "-n", str(int(x[1])),  # wave number
                     "-c", str(x[2]),  # cp deviation
                     "-g", str(x[3]),  # height
                     "-t", str(x[4]),  # thickness
                     "-d", str(int(x[5])),  # number of grousers
                     "-r", str(x[6]),  # rad
                     "-w", str(x[7]),  # width
                     "-s", "1", "-f", "./" + name],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    if (result.returncode != 0):
        print("Wheel generation failed, redoing it...")


for i in range(len(names)):
    f(wheels_to_gen[i], names[i])

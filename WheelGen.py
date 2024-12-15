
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

wheels_to_gen = [[0.02, 3.00000, 0.,  0.06, 0.012, 20.00000, 0.36, 0.39877],
                 [0.02, 3.00000, 0.,  0.06, 0.012, 20.00000, 0.2, 0.39877],
                 [0.02, 3.00000, 0.,  0.01, 0.02, 22.00000, 0.225, 0.39877],
                 [0.02, 3.00000, 0.,  0.05, 0.02, 22.00000, 0.225, 0.39877]
                ]

names = ["mesh_big_rad.obj",
         "mesh_small_rad.obj",
         "mesh_short_grouser.obj",
         "mesh_tall_grouser.obj"
        ]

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

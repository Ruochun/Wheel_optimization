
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


wheels_to_gen = [[0.00208, 1.00000, -0.24094, 0.03667, 0.01059, 26.00000, 0.21148, 0.19074],
                #     [0.01949, 1.00000, -0.01082, 0.09500, 0.01318, 13.00000, 0.15121, 0.17590],
                #  [0.02822, 4.00000, -0.29248, 0.08577, 0.01830, 30.00000, 0.16196, 0.12487]]
                ]

names = ["wheel_22kg_10deg_25cm.obj",
        # "wheel_1.obj", "wheel_2.obj"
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

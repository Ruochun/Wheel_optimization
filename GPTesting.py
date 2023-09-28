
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

def f_eff(x):
    print("A f_eff eva...")
    return 0.


def f_yf(x):
    print("A f_yf eva...")
    return 0.

penalty_res = 10.

pkg = load("gp_model_eff.gz")
GPModel_eff = pkg.models[-1]
GPModel_eff.fit(pkg.x_iters, pkg.func_vals)
pkg = load("gp_model_yforce.gz")
GPModel_yforce = pkg.models[-1]
GPModel_yforce.fit(pkg.x_iters, pkg.func_vals)



def f(x):
    result = sp.run(["python3", "-B", "gen_wheel.py",
                    "-a", str(x[0]),  # amp
                     "-n", str(int(x[1])),  # wave number
                     "-c", str(x[2]),  # cp deviation
                     "-g", str(x[3]),  # height
                     "-t", str(x[4]),  # thickness, non-design
                     "-d", str(int(x[5])),  # number of grousers
                     "-r", str(x[6]),  # rad
                     "-w", str(x[7]),  # width
                     "-s", "1", "-f", "./DEME_exe/src/demo/wheel.obj"],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    if (result.returncode != 0):
        print("Wheel generation failed, redoing it...")
        return penalty_res, -penalty_res  # Very bad efficiency, big penalty

    result = sp.run(["./DEMdemo_Meshed_WheelDP_SlopeSlip_Earth",
                     str(0),
                     str(x[6]),
                     str(x[9]),
                     str(x[3]),
                     str(x[7]),
                     str(x[8]),
                     str(x[2]),
                     "DEMdemo_Wheel_Tests",
                     "./wheel.obj"],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    cwd="/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo")

    if (result.returncode != 0):
        print("Efficiency computation failed, redoing it...")
        return penalty_res, -penalty_res  # Very bad efficiency, big penalty

    result = sp.run(["./DEMdemo_Meshed_Steering_Earth",
                     str(0),
                     str(x[6]),
                     str(x[9]),
                     str(x[3]),
                     str(x[7]),
                     str(x[8]),
                     str(x[2]),
                     "DEMdemo_Wheel_Steer",
                     "./wheel.obj"],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    cwd="/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo")

    if (result.returncode != 0):
        print("Steering computation failed, redoing it...")
        return penalty_res, -penalty_res  # Very bad efficiency, big penalty

    eff_res = penalty_res
    with open("/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo/DEMdemo_Wheel_Tests/efficiency.txt") as myf:
        eff_res = float(next(myf))
    forcey_res = penalty_res
    with open("/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo/DEMdemo_Wheel_Steer/forcey.txt") as myf:
        forcey_res = float(next(myf))

    # print(f"Success! Efficiency: {eff_res:.5f}")
    return -eff_res, forcey_res


space = [Real(0., 0.03, name='amp'),
         Integer(1, 4, name='wn'),
         Real(-0.3, 0.3, name='cp_dev'),
         Real(0.005, 0.15, name='height'),
         Real(0.01, 0.025, name='thickness'),
         Integer(8, 32, name='gn'),
         Real(0.15, 0.5, name='rad'),
         Real(0.1, 0.5, name='width'),
         Real(5., 15., name='slope'),
         Real(22., 132., name='mass')]

sample_points = [
[0.02822, 4.00000, -0.29248, 0.08577, 0.01830, 30.00000, 0.16196, 0.12487, 5.0, 22.0],
[0.00208, 1.00000, -0.24094, 0.03667, 0.01059, 26.00000,0.21148, 0.19074, 10.0, 22.0],
[0.00678, 3.00000, -0.00110, 0.05525, 0.01269, 12.00000, 0.19401, 0.19928, 15.0, 22.0],
[0.00312, 4.00000, -0.01131, 0.06642, 0.01267, 18.00000, 0.18197, 0.17878, 5.0, 66.0],
[0.00619, 1.00000, -0.09755, 0.08044, 0.01025, 15.00000, 0.16422, 0.17886, 10.0, 66.0],
[0.01086, 1.00000, -0.21526, 0.08700, 0.01102, 15.00000, 0.15949, 0.17516, 15.0, 66.0],
[0.00845, 4.00000, 0.11207, 0.07544, 0.01343, 17.00000, 0.16079, 0.19342, 5.0, 110.0],
[0.01949, 1.00000, -0.01082, 0.09500, 0.01318, 13.00000, 0.15121, 0.17590, 10.0, 110.0],
[0.00419, 4.00000, -0.27764, 0.09567, 0.01526, 12.00000, 0.15308, 0.15984, 15.0, 110.0],
]

names = ["GP_optimize_22kg_5deg.obj",
         "GP_optimize_22kg_10deg.obj",
         "GP_optimize_22kg_15deg.obj",
         "GP_optimize_66kg_5deg.obj",
         "GP_optimize_66kg_10deg.obj",
         "GP_optimize_66kg_15deg.obj",
         "GP_optimize_110kg_5deg.obj",
         "GP_optimize_110kg_10deg.obj",
         "GP_optimize_110kg_15deg.obj",
         ]

for i in range(len(sample_points)):
    # do a sample
    # sample_point = np.array([dim.rvs(random_state=None)[0] for dim in space])
    sample_point = np.array(sample_points[i])

    print(names[i] + ":", end=' ')
    print("Amp = %.5f, wave number = %.5f, cp dev = %.5f, height = %.5f, thickness = %.5f, num grousers = %.5f, rad = %.5f, width = %.5f"
        % (sample_point[0], sample_point[1], sample_point[2], sample_point[3], sample_point[4], sample_point[5], sample_point[6], sample_point[7]))

    GP_eff, _ = GPModel_eff.predict(
        sample_point.reshape(1, -1), return_std=True)
    GP_yf, _ = GPModel_yforce.predict(
        sample_point.reshape(1, -1), return_std=True)
    GP_eff = GP_eff[0]
    GP_yf = GP_yf[0]
    print(f"Predicted eff is {GP_eff}; predicted yforce is {GP_yf}", flush=True)

    true_eff, true_yf = f(sample_point)
    print(f"True eff is {true_eff}; true yforce is {true_yf}", flush=True)

    print(
        f"Eff discrepancy is {abs((GP_eff - true_eff) / true_eff * 100.)}%; yforce discrepancy is {abs((GP_yf - true_yf) / true_yf * 100.)}%")

    print("========================================================")

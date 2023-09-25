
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

n_tests = 3

for i in range(n_tests):
    # do a sample
    sample_point = np.array([dim.rvs(random_state=None)[0] for dim in space])
    print("Sample point is", end=' ')
    print(sample_point)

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

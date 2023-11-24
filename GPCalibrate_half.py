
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

penalty_res = -0.2
occu_max = 0.5

rad_cutoff = 0.3 # 0.35
h_cutoff = 0.15

width_max = 0.4 # 0.2
min_yforce = 0.13

wheel_masses = [110.]
slopes = [15.]


def f_eff(x):
    print("A f_eff eva...")
    return 0.


def f_yf(x):
    print("A f_yf eva...")
    return 0.


pkg = load("gp_model_eff_half.gz")
GPModel_eff = pkg.models[-1]
GPModel_eff.fit(pkg.x_iters, pkg.func_vals)
pkg = load("gp_model_yforce_half.gz")
GPModel_yforce = pkg.models[-1]
GPModel_yforce.fit(pkg.x_iters, pkg.func_vals)

# n_initial_points = 2000000
n_interations = 200
n_current = 0

space = [Real(0., 0.03, name='amp'),
         Integer(1, 4, name='wn'),
         Real(-0.3, 0.3, name='cp_dev'),
         Real(0.005, 0.15, name='height'),
         Real(0.01, 0.025, name='thickness'),
         Integer(8, 32, name='gn'),
         Real(0.15, 0.5, name='rad'),
         Real(0.1, width_max, name='width'),
         # Real(0.1, 0.5, name='width'),
         ]
#  Real(5., 15., name='slope'),
#  Real(22., 132., name='mass')]


def run_DEM(x, name):
    result = sp.run(["python3", "-B", "gen_wheel.py",
                    "-a", str(x[0]),  # amp
                     "-n", str(int(x[1])),  # wave number
                     "-c", str(x[2]),  # cp deviation
                     "-g", str(x[3]),  # height
                     "-t", str(x[4]),  # thickness, non-design
                     "-d", str(int(x[5])),  # number of grousers
                     "-r", str(x[6]),  # rad
                     "-w", str(x[7]),  # width
                     "-s", "1", "-f", "./DEME_exe/src/demo/" + name],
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
                     name],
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
                     name],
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


def f(x, slope, mass):
    sample_point = np.append(np.array(x), np.array([slope, mass]))
    # too large a wheel? pass
    occupancy = x[6] + x[3] + utils.deviationCausedHighest(x[2], x[6], x[7])
    if (occupancy > occu_max):
        print(f"Wheel is too big (r = {occupancy}), redoing it...", flush=True)
        return penalty_res # Very bad efficiency, big penalty
    if (x[7] > width_max):
        print(f"Wheel is too wide ({x[7]}), redoing it...", flush=True)
        return penalty_res # Very bad efficiency, big penalty

    if (x[6] <= rad_cutoff) and (x[3] <= h_cutoff):
        GP_eff, _ = GPModel_eff.predict(
            sample_point.reshape(1, -1), return_std=True)
        GP_yf, _ = GPModel_yforce.predict(
            sample_point.reshape(1, -1), return_std=True)
        GP_eff = GP_eff[0]
        GP_yf = GP_yf[0]
    else:
        GP_eff, GP_yf = run_DEM(sample_point, "wheel.obj")

    if (GP_yf < min_yforce):
        print("Steering is too low, redoing it...", flush=True)
        return penalty_res  # Very bad efficiency, big penalty

    # print(f"Success! Efficiency: {-GP_eff:.5f}", flush=True)

    return GP_eff

# wrapped_functions = [partial(f, slope=slope_data[i], mass=wheelmass_data[i], thickness=thickness_data[i]) for i in range(nData)]
# for i, func in enumerate(wrapped_functions):
#     y_samples[i] = func(x_samples[i])[0]


tic = time.perf_counter()

# res = gp_minimize(wrapped_function,                        # the function to minimize
#                   space,                    # the bounds on each dimension of x
#                   #   acq_func="EI",            # the acquisition function
#                   n_restarts_optimizer=5,
#                   n_calls=n_interations,  # the number of evaluations of f
#                   random_state=42,
#                   n_initial_points=n_initial_points,
#                   initial_point_generator="random",
#                   # n_points = 1000,
#                   #   n_jobs=-1
#                   #   verbose=True
#                   )

for slope in slopes:
    for wheel_mass in wheel_masses:
        wrapped_function = partial(f, slope=slope, mass=wheel_mass)

        res = gp_minimize(wrapped_function,                        # the function to minimize
                          space,                    # the bounds on each dimension of x
                          n_calls=n_interations,  # the number of evaluations of f
                          acq_func="EI",            # the acquisition function
                          random_state=42,
                          n_initial_points=50,
                          n_restarts_optimizer=5,
                          n_jobs=1,
                          verbose=True
                          )

        print("===========================================================")

        print("Simulation finished in number of interations = ", n_interations)
        print("Slope = %.5f, Wheel mass = %.5f" % (slope, wheel_mass))
        print("Amp = %.5f, wave number = %.5f, cp dev = %.5f, height = %.5f, thickness = %.5f, num grousers = %.5f, rad = %.5f, width = %.5f; GP_eff(x*)=%.7f"
              % (res.x[0], res.x[1], res.x[2], res.x[3], res.x[4], res.x[5], res.x[6], res.x[7], res.fun))
        #   % (res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], GP_eff_best, GP_yf_best))
        print("===========================================================", flush=True)

toc = time.perf_counter()
print(f"Simulation finished in {toc - tic:0.4f} seconds")

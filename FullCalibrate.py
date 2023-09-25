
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

penalty_res = 100.
occu_max = 0.25

names = ["Amplitude:", "Wave number:", "CP derivation:", "Height:", "Thickness:", "Grouser num:", "Wheel rad:", "Wheel width:",
         "Slope:", "Wheel mass:", "Slip test num:", "Time:", "Energy:", "Force X:", "Force Y:", "Slip:", "Runtime:",
         "Efficiency:", "Z advance:", "SteerSlip:", "Success:"]
x_names = [0, 1, 2, 3, 5, 6, 7]
y_names = [11, 12, 13, 14, 15, 17]
non_design_names = [8, 9]

obsData = sio.loadmat('wheel_data.mat')
my_matrix_name = "filtered_data"
x_data = obsData[my_matrix_name][:, x_names].tolist()
# print(x_data)

thickness_data = obsData[my_matrix_name][:, 4].flatten()
slope_data = obsData[my_matrix_name][:, 8].flatten()
wheelmass_data = obsData[my_matrix_name][:, 9].flatten()
neg_eff_data = -1.0 * obsData[my_matrix_name][:, 17].flatten()
forcey_data = obsData[my_matrix_name][:, 14].flatten()
nData = len(neg_eff_data)

print(f"There are {nData:d} data points")

n_interations = 20
# n_current = -1
min_yforce = 0.2

# space = [Real(0., 0.03, name='amp'),
#          Integer(1, 4, name='wn'),
#          Real(0., 0.3, name='cp_dev'),
#          Real(0.005, 0.15, name='height'),
#          Integer(10, 30, name='gn'),
#          Real(0.1, 0.25, name='rad'),
#          Real(0.05, 0.2, name='width')]
space = [Real(0., 0.03, name='amp'),
         Integer(1, 4, name='wn'),
         Real(-0.3, 0.3, name='cp_dev'),
         Real(0.005, 0.15, name='height'),
         Integer(8, 32, name='gn'),
         Real(0.15, 0.5, name='rad'),
         Real(0.1, 0.5, name='width')]

def f(x, slope, mass, thickness):

    # too large a wheel? pass
    occupancy = x[5] + x[3] + utils.deviationCausedHighest(x[2], x[5], x[6])
    if (occupancy > occu_max):
        print("Wheel is too big, redoing it...")
        return penalty_res  # Very bad efficiency, big penalty

    result = sp.run(["python3", "-B", "gen_wheel.py",
                    "-a", str(x[0]),  # amp
                     "-n", str(x[1]),  # wave number
                     "-c", str(x[2]),  # cp deviation
                     "-g", str(x[3]),  # height
                     "-d", str(x[4]),  # number of grousers
                     "-r", str(x[5]),  # rad
                     "-w", str(x[6]),  # width
                     "-t", str(thickness),  # thickness, non-design
                     "-s", "1", "-f", "./DEME_exe/src/demo/wheel.obj"],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    if (result.returncode != 0):
        print("Wheel generation failed, redoing it...")
        return penalty_res  # Very bad efficiency, big penalty

    result = sp.run(["./DEMdemo_Meshed_WheelDP_SlopeSlip_Earth",
                     str(0),
                     str(x[5]),
                     str(mass),
                     str(x[3]),
                     str(x[6]),
                     str(slope),
                     str(x[2]),
                     "DEMdemo_Wheel_Tests",
                     "./wheel.obj"],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    cwd="/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo")

    if (result.returncode != 0):
        print("Efficiency computation failed, redoing it...")
        return penalty_res  # Very bad efficiency, big penalty

    result = sp.run(["./src/demo/DEMdemo_Meshed_Steering_Earth",
                     str(0),
                     str(x[5]),
                     str(mass),
                     str(x[3]),
                     str(x[6]),
                     str(slope),
                     str(x[2]),
                     "DEMdemo_Wheel_Steer",
                     "./wheel.obj"],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    cwd="/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo")

    if (result.returncode != 0):
        print("Steering computation failed, redoing it...")
        return penalty_res  # Very bad efficiency, big penalty

    eff_res = penalty_res
    with open("/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo/DEMdemo_Wheel_Tests/efficiency.txt") as myf:
        eff_res = float(next(myf))
    forcey_res = penalty_res
    with open("/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo/DEMdemo_Wheel_Steer/forcey.txt") as myf:
        forcey_res = float(next(myf))
    if (forcey_res < min_yforce):
        print("Steering is too low, redoing it...")
        return penalty_res  # Very bad efficiency, big penalty

    print(f"Success! Efficiency: {eff_res:.5f}")
    return -eff_res

# wrapped_functions = [partial(f, slope=slope_data[i], mass=wheelmass_data[i], thickness=thickness_data[i]) for i in range(nData)]
# for i, func in enumerate(wrapped_functions):
#     y_samples[i] = func(x_samples[i])[0]


wrapped_function = partial(f, slope=10.0, mass=110., thickness=0.01)

tic = time.perf_counter()
res = gp_minimize(wrapped_function,                        # the function to minimize
                  space,                    # the bounds on each dimension of x
                  x0=x_data,         # initial data points
                  y0=neg_eff_data,
                  acq_func="EI",            # the acquisition function
                  n_calls=n_interations,  # the number of evaluations of f
                  random_state=42,
                  n_initial_points=1,
                  initial_point_generator="lhs",
                  # n_points = 1000,
                  n_jobs=-1)
toc = time.perf_counter()
print("===========================================================")
print(f"Simulation finished in {toc - tic:0.4f} seconds")
print("Simulation finished in number of interations = ", n_interations)
print("Amp = %.5f, wave number = %.5f, cp dev = %.5f, height = %.5f, num grousers = %.5f, rad = %.5f, width = %.5f; f(x*)=%.7f"
      % (res.x[0], res.x[1], res.x[2], res.x[3], res.x[4], res.x[5], res.x[6], res.fun))
print("===========================================================")

dump(res, "wheel_opt_1.gz")

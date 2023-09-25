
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

penalty_res = 0.
occu_max = 0.25
width_max = 0.2
min_yforce = 0.13

wheel_mass = 110.
slope = 5.


def f_eff(x):
    print("A f_eff eva...")
    return 0.


def f_yf(x):
    print("A f_yf eva...")
    return 0.


pkg = load("gp_model_eff.gz")
GPModel_eff = pkg.models[-1]
GPModel_eff.fit(pkg.x_iters, pkg.func_vals)
pkg = load("gp_model_yforce.gz")
GPModel_yforce = pkg.models[-1]
GPModel_yforce.fit(pkg.x_iters, pkg.func_vals)

n_initial_points = 2000
n_interations = n_initial_points + 50
n_current = 0

space = [Real(0., 0.03, name='amp'),
         Integer(1, 4, name='wn'),
         Real(-0.3, 0.3, name='cp_dev'),
         Real(0.005, 0.15, name='height'),
         Real(0.01, 0.025, name='thickness'),
         Integer(8, 32, name='gn'),
         Real(0.15, 0.5, name='rad'),
         Real(0.1, 0.5, name='width')]
#  Real(5., 15., name='slope'),
#  Real(22., 132., name='mass')]


def f(x, slope, mass):
    sample_point = np.append(np.array(x), np.array([slope, mass]))
    # too large a wheel? pass
    occupancy = x[6] + x[3] + utils.deviationCausedHighest(x[2], x[6], x[7])
    if (occupancy > occu_max):
        print(f"Wheel is too big (r = {occupancy}), redoing it...", flush=True)
        return penalty_res  # Very bad efficiency, big penalty
    if (x[7] > width_max):
        print(f"Wheel is too wide ({x[7]}), redoing it...", flush=True)
        return penalty_res  # Very bad efficiency, big penalty

    GP_eff, _ = GPModel_eff.predict(
        sample_point.reshape(1, -1), return_std=True)
    GP_yf, _ = GPModel_yforce.predict(
        sample_point.reshape(1, -1), return_std=True)
    GP_eff = GP_eff[0]
    GP_yf = GP_yf[0]

    if (GP_yf < min_yforce):
        print("Steering is too low, redoing it...", flush=True)
        return penalty_res  # Very bad efficiency, big penalty

    print(f"Success! Efficiency: {-GP_eff:.5f}", flush=True)
    # n_current += 1
    # if (n_current % 100 == 0):
    #     print(f"{n_current} iterations finished!")
    return GP_eff

# wrapped_functions = [partial(f, slope=slope_data[i], mass=wheelmass_data[i], thickness=thickness_data[i]) for i in range(nData)]
# for i, func in enumerate(wrapped_functions):
#     y_samples[i] = func(x_samples[i])[0]


wrapped_function = partial(f, slope=slope, mass=wheel_mass)

tic = time.perf_counter()
res = gp_minimize(wrapped_function,                        # the function to minimize
                  space,                    # the bounds on each dimension of x
                  #   acq_func="EI",            # the acquisition function
                  n_restarts_optimizer=5,
                  n_calls=n_interations,  # the number of evaluations of f
                  random_state=777,
                  n_initial_points=n_initial_points,
                  initial_point_generator="random",
                  # n_points = 1000,
                  #   n_jobs=-1
                  verbose=True
                  )
toc = time.perf_counter()
print("===========================================================")
print(f"Simulation finished in {toc - tic:0.4f} seconds")
print("Simulation finished in number of interations = ", n_interations)
print("Amp = %.5f, wave number = %.5f, cp dev = %.5f, height = %.5f, thickness = %.5f, num grousers = %.5f, rad = %.5f, width = %.5f; f(x*)=%.7f"
      % (res.x[0], res.x[1], res.x[2], res.x[3], res.x[4], res.x[5], res.x[6], res.x[7], res.fun))
print("===========================================================")

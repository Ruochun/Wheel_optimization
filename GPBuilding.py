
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
x_names = [0, 1, 2, 3, 4, 5, 6, 7]
y_names = [11, 12, 13, 14, 15, 17]
non_design_names = [8, 9]

obsData = sio.loadmat('wheel_data.mat')
my_matrix_name = "filtered_data"
x_data = obsData[my_matrix_name][:, x_names + non_design_names].tolist()
# print(x_data)

thickness_data = obsData[my_matrix_name][:, 4].flatten()
slope_data = obsData[my_matrix_name][:, 8].flatten()
wheelmass_data = obsData[my_matrix_name][:, 9].flatten()
neg_eff_data = -1.0 * obsData[my_matrix_name][:, 17].flatten()
forcey_data = obsData[my_matrix_name][:, 14].flatten()
nData = len(neg_eff_data)

print(f"There are {nData:d} data points")

n_interations = nData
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
         Real(0.01, 0.025, name='thickness'),
         Integer(8, 32, name='gn'),
         Real(0.15, 0.5, name='rad'),
         Real(0.1, 0.5, name='width'),
         Real(5., 15., name='slope'),
         Real(22., 132., name='mass')]


def f_eff(x):
    print("A f_eff eva...")
    return 0.


def f_yf(x):
    print("A f_yf eva...")
    return 0.

# wrapped_functions = [partial(f, slope=slope_data[i], mass=wheelmass_data[i], thickness=thickness_data[i]) for i in range(nData)]
# for i, func in enumerate(wrapped_functions):
#     y_samples[i] = func(x_samples[i])[0]


# wrapped_function = partial(f, slope=10.0, mass=110., thickness=0.01)

tic = time.perf_counter()
res_eff = gp_minimize(f_eff,                        # the function to minimize
                      space,                    # the bounds on each dimension of x
                      x0=x_data,         # initial data points
                      y0=neg_eff_data,
                      n_calls=0,  # the number of evaluations of f
                      random_state=42,
                      n_initial_points=0,
                      n_jobs=-1)
res_yf = gp_minimize(f_yf,                        # the function to minimize
                     space,                    # the bounds on each dimension of x
                     x0=x_data,         # initial data points
                     y0=forcey_data,
                     n_calls=0,  # the number of evaluations of f
                     random_state=42,
                     n_initial_points=0,
                     n_jobs=-1)
toc = time.perf_counter()
print("===========================================================")
print(f"Simulation finished in {toc - tic:0.4f} seconds")
print("Simulation finished in number of interations = ", n_interations)
print("Amp = %.5f, wave number = %.5f, cp dev = %.5f, height = %.5f, thickness = %.5f, num grousers = %.5f, rad = %.5f, width = %.5f, slope = %.5f, mass = %.5f; f(x*)=%.7f"
      % (res_eff.x[0], res_eff.x[1], res_eff.x[2], res_eff.x[3], res_eff.x[4], res_eff.x[5], res_eff.x[6], res_eff.x[7], res_eff.x[8], res_eff.x[9], res_eff.fun))
print("===========================================================")

GPModel_eff = res_eff.models[-1]
GPModel_eff.fit(res_eff.x_iters, res_eff.func_vals)

# n_tests = 3
# for i in range(n_tests):
#     # do a sample
#     sample_point = np.array([dim.rvs(random_state=None)[0] for dim in space])
#     print("Sample point is", end=' ')
#     print(sample_point)

#     GP_eff, _ = GPModel_eff.predict(
#         sample_point.reshape(1, -1), return_std=True)
#     GP_eff = GP_eff[0]
#     print(f"Predicted eff is {GP_eff}", flush=True)

dump(res_eff, "gp_model_eff.gz")
dump(res_yf, "gp_model_yforce.gz")

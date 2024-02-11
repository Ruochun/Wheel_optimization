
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

penalty_res = 2.
occu_max = 0.15 # 0.5 # 0.25
width_max = 0.2 # 0.4
min_yforce = 0.13

wheel_masses = [25./4.]#[22., 66., 110.]
slopes = [5., 10., 15.]
Gs = [9.81]#[1.62, 9.81]
AngVs = [0.4, 0.8, 1.6]#[0.8]
mus = [0.4]


def f_eff(x):
    print("A f_eff eva...")
    return 0.


def f_yf(x):
    print("A f_yf eva...")
    return 0.


pkg = load("gp_model_eff.gz")
GPModel_eff = pkg.models[-1]
GPModel_eff.fit(pkg.x_iters, pkg.func_vals)

pkg = load("gp_model_slip.gz")
GPModel_slip = pkg.models[-1]
GPModel_slip.fit(pkg.x_iters, pkg.func_vals)

pkg = load("gp_model_power.gz")
GPModel_power = pkg.models[-1]
GPModel_power.fit(pkg.x_iters, pkg.func_vals)

pkg = load("gp_model_yforce.gz")
GPModel_yforce = pkg.models[-1]
GPModel_yforce.fit(pkg.x_iters, pkg.func_vals)


n_initial_points = 5000000#2000000
n_interations = n_initial_points + 0
n_current = 0

space = [Real(0., 0.03, name='amp'),
         Integer(1, 4, name='wn'),
         Real(-0.3, 0.3, name='cp_dev'),
         Real(0.005, 0.25, name='height'),
         Real(0.01, 0.025, name='thickness'),
         Integer(4, 32, name='gn'),
        Real(0.1, 0.15, name='rad'), #  Real(0.1, 0.5, name='rad'),
        Real(0.1, 0.11, name='width'), #  Real(0.1, 0.5, name='width'),
        #  Real(5., 20., name='slope'),
        #  Real(22., 132., name='mass'),
        # Real(0.2, 2.0, name='angv'),
        #  Real(1., 10., name='G'),
        # Real(0.1, 1.2, name='mu')
        ]

space_v = Real(0.2, 2.0, name='angv')

def getNASAPerformance(mass, slope, angv, G, mu):
    result = sp.run(["./DEMdemo_Meshed_WheelDP_SlopeSlip_Earth",
                     str(0), # sim num
                     str(0.114), # rad
                     str(mass),
                     str(0.0), # height
                     str(0.05), # width
                     str(slope),
                     str(0.0), # cp deviation
                     "DEMdemo_Wheel_Tests",
                    #  "/srv/home/rzhang294/Wheel_optimization/DEME_exe/data/mesh/rover_wheels/Moon_rover_wheel.obj",
                     "/srv/home/rzhang294/Wheel_optimization/DEME_exe/data/mesh/rover_wheels/lab_rover_wheel.obj",
                     str(angv),
                     str(G),
                     str(mu)],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    cwd="/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo")

    if (result.returncode != 0):
        raise Exception("Slip computation failed")

    result = sp.run(["./DEMdemo_Meshed_Steering_Earth",
                     str(0), # sim num
                     str(0.114), # rad
                     str(mass),
                     str(0.0), # height
                     str(0.05), # width
                     str(slope),
                     str(0.0), # cp deviation
                     "DEMdemo_Wheel_Steer",
                    #  "/srv/home/rzhang294/Wheel_optimization/DEME_exe/data/mesh/rover_wheels/Moon_rover_wheel.obj",
                     "/srv/home/rzhang294/Wheel_optimization/DEME_exe/data/mesh/rover_wheels/lab_rover_wheel.obj",
                     str(angv),
                     str(G),
                     str(mu)],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    cwd="/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo")

    if (result.returncode != 0):
        raise Exception("Steering computation failed")

    eff_res = penalty_res
    with open("/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo/DEMdemo_Wheel_Tests/efficiency.txt") as myf:
        eff_res = float(next(myf))

    slip_res = penalty_res
    with open("/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo/DEMdemo_Wheel_Tests/slip.txt") as myf:
        slip_res = float(next(myf))

    power_res = 1e6 * penalty_res
    with open("/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo/DEMdemo_Wheel_Tests/power.txt") as myf:
        power_res = float(next(myf))

    forcey_res = -penalty_res
    with open("/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo/DEMdemo_Wheel_Steer/forcey.txt") as myf:
        forcey_res = float(next(myf))

    # print(f"Success! Efficiency: {eff_res:.5f}")
    return -eff_res, slip_res, power_res, forcey_res


def f(arr, neg_NASA_eff, NASA_slip, NASA_power, NASA_forcey):
    x = np.array(arr)
    # too large a wheel? pass
    occupancy = x[6] + x[3] + utils.deviationCausedHighest(x[2], x[6], x[7])
    if (occupancy > occu_max):
        # print(f"Wheel is too big (r = {occupancy}), redoing it...", flush=True)
        return penalty_res, penalty_res, penalty_res, penalty_res
    if (x[7] > width_max):
        # print(f"Wheel is too wide ({x[7]}), redoing it...", flush=True)
        return penalty_res, penalty_res, penalty_res, penalty_res

    GP_eff = GPModel_eff.predict(
        x.reshape(1, -1), return_std=False)
    GP_slip = GPModel_slip.predict(
        x.reshape(1, -1), return_std=False)
    GP_power = GPModel_power.predict(
        x.reshape(1, -1), return_std=False)
    GP_yf = GPModel_yforce.predict(
        x.reshape(1, -1), return_std=False)
    GP_eff = GP_eff[0]
    GP_slip = GP_slip[0]
    GP_power = GP_power[0]
    GP_yf = GP_yf[0]

    if (GP_yf < NASA_forcey):
        return penalty_res, penalty_res, penalty_res, penalty_res
    if (GP_power > NASA_power):
        return penalty_res, penalty_res, penalty_res, penalty_res

    # print(f"Success! Efficiency: {-GP_eff:.5f}", flush=True)

    return GP_eff, GP_slip, GP_power, GP_yf

# wrapped_functions = [partial(f, slope=slope_data[i], mass=wheelmass_data[i], thickness=thickness_data[i]) for i in range(nData)]
# for i, func in enumerate(wrapped_functions):
#     y_samples[i] = func(x_samples[i])[0]


# wrapped_function = partial(f, slope=slope, mass=wheel_mass)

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
        for G in Gs:
            # for angv in AngVs:
                for mu in mus:
                    GP_eff_best = 0.
                    GP_slip_best = 10.
                    GP_power_best = 0.
                    GP_yf_best = 0.
                    res = []

                    # angv = space_v.rvs()[0]
                    angv_orig = 1.57
                    # Get the performance of baseline NASA design
                    neg_NASA_eff, NASA_slip, NASA_power, NASA_forcey = getNASAPerformance(wheel_mass, slope, angv_orig, G, mu) 

                    for i in range(n_initial_points):
                        random_point = [dim.rvs()[0] for dim in space]
                        angv = space_v.rvs()[0]
                        random_point.append(slope)
                        random_point.append(wheel_mass)
                        random_point.append(angv)
                        random_point.append(G)
                        random_point.append(mu)
                        GP_eff, GP_slip, GP_power, GP_yf = f(random_point, neg_NASA_eff, NASA_slip, NASA_power, NASA_forcey)
                        #if GP_slip < GP_slip_best:
                        if GP_eff < GP_eff_best: # negative eff needs to be smaller
                            GP_eff_best = GP_eff
                            GP_slip_best = GP_slip
                            GP_power_best = GP_power
                            GP_yf_best = GP_yf
                            res = random_point


                    print("===========================================================")
                
                    print("Simulation finished in number of interations = ", n_interations)
                    print("Slope = %.5f, Wheel mass = %.5f, G = %.5f" % (slope, wheel_mass, G))
                    print("NASA design: GP_eff(x*)=%.7f, GP_slip(x*)=%.7f, GP_power(x*)=%.7f, GP_yf(x*)=%.7f"
                        % (-neg_NASA_eff, NASA_slip, NASA_power, NASA_forcey))
                    print("Opt design: GP_eff(x*)=%.7f, GP_slip(x*)=%.7f, GP_power(x*)=%.7f, GP_yf(x*)=%.7f;\nAmp = %.5f, wave number = %.5f, cp dev = %.5f, height = %.5f, thickness = %.5f, num grousers = %.5f, rad = %.5f, width = %.5f, angv = %.5f, mu = %.5f"
                        % (-GP_eff_best, GP_slip_best, GP_power_best, GP_yf_best, res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[10], res[12]))
                    print("===========================================================", flush=True)

toc = time.perf_counter()
print(f"Simulation finished in {toc - tic:0.4f} seconds")

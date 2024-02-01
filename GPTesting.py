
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



def f(x, name):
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
        return penalty_res, penalty_res, 1e6 * penalty_res, -penalty_res  # Very bad efficiency, big penalty

    result = sp.run(["./DEMdemo_Meshed_WheelDP_SlopeSlip_Earth",
                     str(0),
                     str(x[6]),
                     str(x[9]),
                     str(x[3]),
                     str(x[7]),
                     str(x[8]),
                     str(x[2]),
                     "DEMdemo_Wheel_Tests",
                     name,
                     str(x[10]),
                     str(x[11]),
                     str(x[12])],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    cwd="/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo")

    if (result.returncode != 0):
        print("Slip computation failed, redoing it...")
        return penalty_res, penalty_res, 1e6 * penalty_res, -penalty_res  # Very bad efficiency, big penalty

    result = sp.run(["./DEMdemo_Meshed_Steering_Earth",
                     str(0),
                     str(x[6]),
                     str(x[9]),
                     str(x[3]),
                     str(x[7]),
                     str(x[8]),
                     str(x[2]),
                     "DEMdemo_Wheel_Steer",
                     name,
                     str(x[10]),
                     str(x[11]),
                     str(x[12])],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    cwd="/srv/home/rzhang294/Wheel_optimization/DEME_exe/src/demo")

    if (result.returncode != 0):
        print("Steering computation failed, redoing it...")
        return penalty_res, penalty_res, 1e6 * penalty_res, -penalty_res  # Very bad efficiency, big penalty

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




# sample_points = [
# [0.02159, 3.00000, -0.29819, 0.08742, 0.02434, 32.00000, 0.16012, 0.18887, 5.0, 22.0],
# [0.00656, 4.00000, -0.02265, 0.06613, 0.01489, 12.00000, 0.18262, 0.18536, 5.0, 66.0],
# [0.00253, 2.00000, 0.04365, 0.08987, 0.01115, 17.00000, 0.15472, 0.19087, 5.0, 110.0],
# [0.00745, 1.00000,-0.04515, 0.03692, 0.01280, 19.00000, 0.21066, 0.18908, 10.0, 22.0],
# [0.00154, 4.00000, 0.02273, 0.08678, 0.01180, 13.00000, 0.15271, 0.19060, 10.0, 66.0],
# [0.01300, 2.00000, -0.06049, 0.09700, 0.01077, 13.00000, 0.15167,0.19275, 10.0, 110.0],
# [0.00236, 3.00000, -0.01467, 0.07635, 0.01237, 9.00000,0.16479, 0.18994, 15.0, 22.0],
# [0.00526, 2.00000, -0.07226, 0.09918, 0.01492, 9.00000, 0.15025, 0.17339, 15.0, 66.0],
# [0.02012, 2.00000, 0.00390, 0.09218, 0.01307, 10.00000, 0.15480, 0.19288, 15.0, 110.0],
# ]

# names = ["GP_optimize_22kg_5deg_25cm.obj",
#          "GP_optimize_66kg_5deg_25cm.obj",
#          "GP_optimize_110kg_5deg_25cm.obj",
#          "GP_optimize_22kg_10deg_25cm.obj",
#          "GP_optimize_66kg_10deg_25cm.obj",
#          "GP_optimize_110kg_10deg_25cm.obj",
#          "GP_optimize_22kg_15deg_25cm.obj",
#          "GP_optimize_66kg_15deg_25cm.obj",
#          "GP_optimize_110kg_15deg_25cm.obj",
#          ]


# sample_points = [
# [0.00114, 4.00000, -0.04291, 0.00578, 0.02470, 12.00000, 0.49214, 0.38511, 5.0, 22.0],
# [0.02294, 2.00000, -0.04727, 0.01329, 0.02259, 13.00000, 0.48337, 0.39561, 5.0, 66.0],
# [0.02729, 1.00000, -0.07490, 0.02572, 0.01161, 32.00000, 0.46553, 0.38347, 5.0, 110.0],
# [0.01152, 2.00000, -0.00029, 0.01404, 0.02440, 16.00000, 0.48121, 0.39632, 10.0, 22.0],
# [0.00313, 3.00000, -0.06166, 0.02867, 0.01331, 31.00000,0.46903, 0.38963, 10.0, 66.0],
# [0.00106, 2.00000, -0.01000, 0.05163, 0.01142, 19.00000, 0.44077,0.39842, 10.0, 110.0],
# [0.02601, 1.00000, 0.01005, 0.02911, 0.01038, 18.00000,0.46606, 0.36983, 15.0, 22.0],
# [0.00967, 2.00000, -0.00107, 0.06491, 0.01131, 15.00000, 0.43256, 0.38266, 15.0, 66.0],
# [0.00012, 2.00000, -0.03089, 0.07625, 0.01381, 18.00000, 0.42006, 0.39651, 15.0, 110.0],
# ]


# names = ["GP_optimize_22kg_5deg_50cmR_40cmW.obj",
#          "GP_optimize_66kg_5deg_50cmR_40cmW.obj",
#          "GP_optimize_110kg_5deg_50cmR_40cmW.obj",
#          "GP_optimize_22kg_10deg_50cmR_40cmW.obj",
#          "GP_optimize_66kg_10deg_50cmR_40cmW.obj",
#          "GP_optimize_110kg_10deg_50cmR_40cmW.obj",
#          "GP_optimize_22kg_15deg_50cmR_40cmW.obj",
#          "GP_optimize_66kg_15deg_50cmR_40cmW.obj",
#          "GP_optimize_110kg_15deg_50cmR_40cmW.obj",
#          ]



space = [Real(0., 0.03, name='amp'), #0
         Integer(1, 4, name='wn'), #1
         Real(-0.3, 0.3, name='cp_dev'), #2
         Real(0.005, 0.25, name='height'), #3
         Real(0.01, 0.025, name='thickness'), #4
         Integer(4, 32, name='gn'), #5
        Real(0.1, 0.5, name='rad'), #6
        Real(0.1, 0.5, name='width'), #7
        #  Real(5., 20., name='slope'), #8
        #  Real(22., 132., name='mass'), #9
         Real(0.2, 2.0, name='angv'), #10
        #  Real(1., 10., name='G'), #11
         Real(0.1, 1.2, name='mu')] #12

# sample_points = [[0.00102, 1.00000, -0.01147, 0.06503, 0.01067, 15.00000, 0.16036, 0.18827, 5.00000, 22.00000, 0.23973, 1.62000, 0.62835], 
# [0.00042, 1.00000, 0.03347, 0.05813, 0.01413, 19.00000, 0.18385, 0.18749, 5.00000, 22.00000, 0.31319, 9.81000, 0.30260], 
# [0.00770, 1.00000, -0.16510, 0.13853, 0.01377, 10.00000, 0.11142, 0.18227, 5.00000, 66.00000, 0.29729, 1.62000, 0.54670], 
# [0.00640, 1.00000, -0.03895, 0.11042, 0.01176, 9.00000, 0.13842, 0.18077, 5.00000, 66.00000, 0.50489, 9.81000, 0.57024], 
# [0.01804, 1.00000, -0.00243, 0.12476, 0.01313, 11.00000, 0.11640, 0.18252, 5.00000, 110.00000, 0.28291, 1.62000, 0.89696], 
# [0.00370, 1.00000, -0.04125, 0.14663, 0.01310, 13.00000, 0.10298, 0.19729, 5.00000, 110.00000, 0.29030, 9.81000, 1.17344], 
# [0.00494, 1.00000, 0.27906, 0.11503, 0.01201, 9.00000, 0.10813, 0.14996, 10.00000, 22.00000, 0.52650, 1.62000, 0.24154], 
# [0.00644, 1.00000, 0.10974, 0.10127, 0.01267, 10.00000, 0.13563, 0.15836, 10.00000, 22.00000, 0.74320, 9.81000, 0.36227], 
# [0.00861, 1.00000, -0.00074, 0.12007, 0.01428, 8.00000, 0.12562, 0.17513, 10.00000, 66.00000, 0.34426, 1.62000, 0.15929], 
# [0.00619, 1.00000, -0.01058, 0.11475, 0.01565, 8.00000, 0.13380, 0.18722, 10.00000, 66.00000, 0.86609, 9.81000, 0.16951], 
# [0.00061, 4.00000, 0.02617, 0.12826, 0.01138, 9.00000, 0.11686, 0.19696, 10.00000, 110.00000, 0.20774, 1.62000, 0.78310], 
# [0.00245, 1.00000, 0.07263, 0.10786, 0.01863, 10.00000, 0.13437, 0.19591, 10.00000, 110.00000, 0.38723, 9.81000, 0.37839], 
# [0.00008, 1.00000, 0.03627, 0.11401, 0.01446, 13.00000, 0.12899, 0.17453, 15.00000, 22.00000, 1.30962, 1.62000, 0.12953], 
# [0.00557, 1.00000, 0.01547, 0.12683, 0.01413, 8.00000, 0.11867, 0.16767, 15.00000, 22.00000, 1.04865, 9.81000, 0.20904], 
# [0.00370, 1.00000, 0.21624, 0.12190, 0.01055, 12.00000, 0.10670, 0.18423, 15.00000, 66.00000, 0.29128, 1.62000, 0.28913], 
# [0.00549, 1.00000, 0.04432, 0.13564, 0.01014, 10.00000, 0.10985, 0.17341, 15.00000, 66.00000, 0.45991, 9.81000, 0.34105], 
# [0.00422, 1.00000, 0.22247, 0.11985, 0.01138, 7.00000, 0.10673, 0.19882, 15.00000, 110.00000, 0.23178, 1.62000, 0.10627], 
# [0.00037, 4.00000, -0.05684, 0.14113, 0.01010, 12.00000, 0.10875, 0.17810, 15.00000, 110.00000, 1.05590, 9.81000, 0.27114]]


sample_points = [[0.02736, 1.00000, -0.28120, 0.11184, 0.02260, 28.00000, 0.13529, 0.19099, 5.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
[0.01488, 1.00000, 0.01484, 0.01902, 0.01463, 21.00000, 0.22779, 0.19696, 5.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
[0.00037, 1.00000, 0.10347, 0.08229, 0.01136, 14.00000, 0.15369, 0.19598, 5.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
[0.00002, 1.00000, 0.04004, 0.05760, 0.01352, 23.00000, 0.16486, 0.19681, 5.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
[0.00069, 1.00000, 0.10139, 0.11096, 0.01224, 12.00000, 0.12863, 0.19981, 5.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
[0.00108, 2.00000, 0.09268, 0.10202, 0.01130, 14.00000, 0.13716, 0.19921, 5.00000, 110.00000, 0.80000, 9.81000, 0.40000], 
[0.00058, 3.00000, -0.00106, 0.03291, 0.01488, 24.00000, 0.21574, 0.18731, 10.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
[0.00149, 1.00000, -0.12660, 0.02340, 0.01565, 25.00000, 0.22658, 0.19067, 10.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
[0.00036, 2.00000, -0.17368, 0.07107, 0.01055, 12.00000, 0.17834, 0.19850, 10.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
[0.00300, 1.00000, -0.04778, 0.07486, 0.01226, 16.00000, 0.15484, 0.19886, 10.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
[0.00095, 3.00000, 0.14873, 0.12705, 0.02034, 11.00000, 0.10955, 0.19735, 10.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
[0.00238, 2.00000, 0.09733, 0.10072, 0.01131, 11.00000, 0.12915, 0.19975, 10.00000, 110.00000, 0.80000, 9.81000, 0.40000], 
[0.01624, 4.00000, -0.00114, 0.12700, 0.02388, 5.00000, 0.12037, 0.19842, 15.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
[0.00039, 1.00000, -0.20379, 0.05545, 0.02483, 12.00000, 0.19224, 0.19777, 15.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
[0.00130, 3.00000, -0.04375, 0.11810, 0.01212, 10.00000, 0.12586, 0.19702, 15.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
[0.00290, 2.00000, 0.14138, 0.10160, 0.01031, 9.00000, 0.10288, 0.19793, 15.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
[0.00367, 4.00000, 0.18185, 0.11840, 0.02453, 9.00000, 0.10427, 0.18314, 15.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
[0.00111, 3.00000, -0.21180, 0.13681, 0.01354, 12.00000, 0.10237, 0.19272, 15.00000, 110.00000, 0.80000, 9.81000, 0.40000]]



names = ["GP_optimize_22kg_5deg_25cm_moon.obj",
        "GP_optimize_22kg_5deg_25cm_Earth.obj",
        "GP_optimize_66kg_5deg_25cm_moon.obj",
         "GP_optimize_66kg_5deg_25cm_Earth.obj",
          "GP_optimize_110kg_5deg_25cm_moon.obj",
         "GP_optimize_110kg_5deg_25cm_Earth.obj",

         "GP_optimize_22kg_10deg_25cm_moon.obj",
          "GP_optimize_22kg_10deg_25cm_Earth.obj",
         "GP_optimize_66kg_10deg_25cm_moon.obj",
         "GP_optimize_66kg_10deg_25cm_Earth.obj",
         "GP_optimize_110kg_10deg_25cm_moon.obj",
         "GP_optimize_110kg_10deg_25cm_Earth.obj",

         "GP_optimize_22kg_15deg_25cm_moon.obj",
         "GP_optimize_22kg_15deg_25cm_Earth.obj",
         "GP_optimize_66kg_15deg_25cm_moon.obj",
         "GP_optimize_66kg_15deg_25cm_Earth.obj",
         "GP_optimize_110kg_15deg_25cm_moon.obj",
          "GP_optimize_110kg_15deg_25cm_Earth.obj"
         ]

for i in range(len(sample_points)):
    # do a sample
    # sample_point = np.array([dim.rvs(random_state=None)[0] for dim in space])
    sample_point = np.array(sample_points[i])

    print(names[i] + ":", end=' ')
    print("Slope = %.5f, Wheel mass = %.5f, Ang vel = %.5f, G = %.5f, mu = %.5f" 
        % (sample_point[8], sample_point[9], sample_point[10], sample_point[11], sample_point[12]))
    print("Amp = %.5f, wave number = %.5f, cp dev = %.5f, height = %.5f, thickness = %.5f, num grousers = %.5f, rad = %.5f, width = %.5f"
        % (sample_point[0], sample_point[1], sample_point[2], sample_point[3], sample_point[4], sample_point[5], sample_point[6], sample_point[7]))

    GP_eff, _ = GPModel_eff.predict(
        sample_point.reshape(1, -1), return_std=True)
    GP_slip, _ = GPModel_slip.predict(
        sample_point.reshape(1, -1), return_std=True)
    GP_power, _ = GPModel_power.predict(
        sample_point.reshape(1, -1), return_std=True)
    GP_yf, _ = GPModel_yforce.predict(
        sample_point.reshape(1, -1), return_std=True)
    GP_eff = GP_eff[0]
    GP_slip = GP_slip[0]
    GP_power = GP_power[0]
    GP_yf = GP_yf[0]
    print(f"Predicted eff is {GP_eff}; predicted slip is {GP_slip}; predicted power is {GP_power}; predicted yforce is {GP_yf}", flush=True)

    true_eff, true_slip, true_power, true_yf = f(sample_point, names[i])
    print(f"True eff is {true_eff}; true slip is {true_slip}; true power is {true_power}; true yforce is {true_yf}", flush=True)

    print(
        f"Eff discrepancy is {abs((GP_eff - true_eff) / true_eff * 100.)}%; slip discrepancy is {abs((GP_slip - true_slip) / true_slip * 100.)}%; power discrepancy is {abs((GP_power - true_power) / true_power * 100.)}%; yforce discrepancy is {abs((GP_yf - true_yf) / true_yf * 100.)}%")

    print("========================================================")

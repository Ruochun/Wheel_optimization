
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

# sample_points = [[0.01677, 3.00000, 0.07333, 0.00514, 0.01792, 24.00000, 0.36610, 0.38369, 5.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
# [0.01746, 2.00000, -0.02107, 0.00649, 0.01256, 19.00000, 0.33461, 0.39504, 5.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
# [0.02694, 1.00000, 0.02864, 0.01203, 0.02159, 31.00000, 0.46153, 0.37956, 5.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
# [0.02853, 1.00000, -0.06951, 0.01738, 0.01323, 30.00000, 0.40590, 0.39723, 5.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
# [0.00872, 1.00000, -0.00744, 0.04014, 0.01089, 25.00000, 0.44932, 0.39542, 5.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
# [0.00198, 2.00000, -0.09817, 0.04264, 0.01079, 23.00000, 0.44502, 0.38510, 5.00000, 110.00000, 0.80000, 9.81000, 0.40000], 
# [0.01297, 2.00000, -0.06512, 0.01327, 0.01327, 25.00000, 0.33482, 0.39672, 10.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
# [0.01729, 1.00000, -0.13578, 0.00744, 0.01031, 31.00000, 0.31794, 0.39916, 10.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
# [0.00141, 1.00000, -0.04081, 0.05063, 0.01428, 18.00000, 0.32473, 0.39847, 10.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
# [0.00013, 3.00000, -0.08921, 0.04423, 0.01193, 15.00000, 0.29322, 0.39432, 10.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
# [0.00031, 4.00000, -0.11522, 0.07062, 0.01167, 17.00000, 0.31811, 0.38306, 10.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
# [0.00134, 2.00000, -0.08931, 0.07196, 0.01159, 13.00000, 0.28491, 0.39751, 10.00000, 110.00000, 0.80000, 9.81000, 0.40000], 
# [0.02603, 4.00000, -0.06633, 0.24628, 0.01771, 4.00000, 0.12980, 0.35406, 15.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
# [0.00336, 1.00000, -0.29433, 0.01626, 0.01023, 32.00000, 0.27502, 0.39191, 15.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
# [0.00113, 4.00000, -0.10098, 0.07625, 0.01031, 13.00000, 0.23994, 0.38495, 15.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
# [0.01059, 2.00000, -0.13324, 0.04778, 0.01013, 14.00000, 0.25083, 0.39348, 15.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
# [0.00485, 3.00000, 0.19571, 0.10046, 0.02054, 11.00000, 0.18398, 0.39416, 15.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
# [0.00491, 2.00000, -0.26609, 0.06462, 0.01091, 14.00000, 0.26939, 0.39302, 15.00000, 110.00000, 0.80000, 9.81000, 0.40000]]


sample_points = [
[0.00059, 4.00000, -0.02310, 0.03811, 0.01223, 23.00000, 0.27441, 0.27943, 5.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
[0.02192, 2.00000, 0.11726, 0.01294, 0.01525, 21.00000, 0.20742, 0.39347, 5.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
[0.00191, 3.00000, 0.04774, 0.04067, 0.01733, 18.00000, 0.29161, 0.39238, 5.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
[0.00411, 2.00000, -0.02163, 0.03656, 0.01647, 17.00000, 0.24557, 0.39969, 5.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
[0.00400, 1.00000, 0.06701, 0.03565, 0.01111, 24.00000, 0.42439, 0.37787, 5.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
[0.00421, 2.00000, -0.08300, 0.05750, 0.01043, 19.00000, 0.29963, 0.37592, 5.00000, 110.00000, 0.80000, 9.81000, 0.40000], 
[0.01590, 4.00000, 0.03773, 0.24793, 0.02337, 5.00000, 0.14332, 0.37933, 10.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
[0.02823, 2.00000, 0.02955, 0.04760, 0.01210, 11.00000, 0.12273, 0.39077, 10.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
[0.00203, 2.00000, -0.02362, 0.07673, 0.01276, 11.00000, 0.21331, 0.39054, 10.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
[0.00308, 1.00000, 0.07894, 0.05208, 0.01189, 14.00000, 0.17571, 0.39819, 10.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
[0.00515, 3.00000, 0.02869, 0.08491, 0.01169, 10.00000, 0.20543, 0.39826, 10.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
[0.00592, 2.00000, 0.02319, 0.07882, 0.01553, 13.00000, 0.17043, 0.39976, 10.00000, 110.00000, 0.80000, 9.81000, 0.40000], 
[0.02982, 4.00000, -0.11055, 0.14643, 0.02141, 4.00000, 0.14216, 0.35761, 15.00000, 22.00000, 0.80000, 1.62000, 0.40000], 
[0.02709, 1.00000, -0.14938, 0.05567, 0.01008, 9.00000, 0.13139, 0.37118, 15.00000, 22.00000, 0.80000, 9.81000, 0.40000], 
[0.00094, 2.00000, 0.10102, 0.08977, 0.01194, 12.00000, 0.12977, 0.36691, 15.00000, 66.00000, 0.80000, 1.62000, 0.40000], 
[0.00870, 2.00000, 0.02097, 0.06007, 0.01556, 12.00000, 0.15692, 0.39065, 15.00000, 66.00000, 0.80000, 9.81000, 0.40000], 
[0.00749, 3.00000, 0.25063, 0.11755, 0.02104, 11.00000, 0.11715, 0.39877, 15.00000, 110.00000, 0.80000, 1.62000, 0.40000], 
[0.00054, 3.00000, -0.14435, 0.08541, 0.01435, 11.00000, 0.14825, 0.39356, 15.00000, 110.00000, 0.80000, 9.81000, 0.40000]
]

names = [
        "GP_optimize_22kg_5deg_50cm_moon.obj",
        "GP_optimize_22kg_5deg_50cm_Earth.obj",
        "GP_optimize_66kg_5deg_50cm_moon.obj",
         "GP_optimize_66kg_5deg_50cm_Earth.obj",
          "GP_optimize_110kg_5deg_50cm_moon.obj",
         "GP_optimize_110kg_5deg_50cm_Earth.obj",

         "GP_optimize_22kg_10deg_50cm_moon.obj",
          "GP_optimize_22kg_10deg_50cm_Earth.obj",
         "GP_optimize_66kg_10deg_50cm_moon.obj",
         "GP_optimize_66kg_10deg_50cm_Earth.obj",
         "GP_optimize_110kg_10deg_50cm_moon.obj",
         "GP_optimize_110kg_10deg_50cm_Earth.obj",

         "GP_optimize_22kg_15deg_50cm_moon.obj",
         "GP_optimize_22kg_15deg_50cm_Earth.obj",
         "GP_optimize_66kg_15deg_50cm_moon.obj",
         "GP_optimize_66kg_15deg_50cm_Earth.obj",
         "GP_optimize_110kg_15deg_50cm_moon.obj",
          "GP_optimize_110kg_15deg_50cm_Earth.obj"
         ]

# names = ["GP_optimize_22kg_5deg_25cm_moon.obj",
#         "GP_optimize_22kg_5deg_25cm_Earth.obj",
#         "GP_optimize_66kg_5deg_25cm_moon.obj",
#          "GP_optimize_66kg_5deg_25cm_Earth.obj",
#           "GP_optimize_110kg_5deg_25cm_moon.obj",
#          "GP_optimize_110kg_5deg_25cm_Earth.obj",

#          "GP_optimize_22kg_10deg_25cm_moon.obj",
#           "GP_optimize_22kg_10deg_25cm_Earth.obj",
#          "GP_optimize_66kg_10deg_25cm_moon.obj",
#          "GP_optimize_66kg_10deg_25cm_Earth.obj",
#          "GP_optimize_110kg_10deg_25cm_moon.obj",
#          "GP_optimize_110kg_10deg_25cm_Earth.obj",

#          "GP_optimize_22kg_15deg_25cm_moon.obj",
#          "GP_optimize_22kg_15deg_25cm_Earth.obj",
#          "GP_optimize_66kg_15deg_25cm_moon.obj",
#          "GP_optimize_66kg_15deg_25cm_Earth.obj",
#          "GP_optimize_110kg_15deg_25cm_moon.obj",
#           "GP_optimize_110kg_15deg_25cm_Earth.obj"
#          ]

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

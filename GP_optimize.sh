#!/usr/bin/env bash
#SBATCH --partition=sbel
#SBATCH --qos=priority
#SBATCH --time=5-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --ntasks-per-node=1
##SBATCH --gres=gpu:a100:1
##SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --output=GP_optimize_110kg_5deg.out
#SBATCH --mem=40000

module load nvidia/cuda/12.0.0 gcc
# conda activate galmesh_grouser
# python3 -B Calibrate.py
python3 -B GPCalibrate.py

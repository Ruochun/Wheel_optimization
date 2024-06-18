#!/usr/bin/env bash
#SBATCH --partition=sbel
#SBATCH --qos=priority
#SBATCH --time=8-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --ntasks-per-node=1
##SBATCH --gres=gpu:a100:1
#SBATCH --gres=gpu:rtx2080ti:2
#SBATCH --output=GP_validate_R0.5_W0.4_safety0.85_1.out
#SBATCH --mem=100000

module load nvidia/cuda/12.0.0 gcc
# conda activate galmesh_grouser
# python3 -B Calibrate.py
python3 -B GPTesting.py

#!/usr/bin/env bash
#SBATCH --partition=sbel
#SBATCH --qos=priority
#SBATCH --time=8-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
##SBATCH --gres=gpu:rtx2080ti:2
#SBATCH --output=GP_optimality_show_two_cm_devia.out
#SBATCH --mem=100000

# conda activate galmesh_grouser
# python3 -B Calibrate.py
python3 -B GPTesting.py

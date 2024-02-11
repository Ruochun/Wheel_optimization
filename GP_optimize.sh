#!/usr/bin/env bash
#SBATCH --partition=sbel
##SBATCH --partition=research
##SBATCH --qos=priority
#SBATCH --time=1-20:00:00
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
##SBATCH --gres=gpu:rtx2080ti:2
##SBATCH --gres=gpu:rtxa4500:2
##SBATCH --gres=gpu:2
##SBATCH --output=GP_optimize_R0.5_110kg_W0.4_half_Dataset.out
##SBATCH --output=GP_optimize_R0.25_W0.2.out
##SBATCH --output=GP_optimize_R0.15_W0.11_22kg.out
#SBATCH --output=TEP.OUT
##SBATCH --mem=80000
#SBATCH --mem=100000
##SBATCH --nodelist=euler18

module load nvidia/cuda/12.0.0 gcc
# conda activate galmesh_grouser
#python3 -B GPCalibrate_half.py
python3 -B GPCalibrate.py

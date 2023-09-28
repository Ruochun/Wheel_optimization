#!/usr/bin/env bash
#SBATCH --partition=sbel
#SBATCH --qos=priority
#SBATCH --time=5-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --ntasks-per-node=1
##SBATCH --gres=gpu:a100:1
##SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --output=Wheel_gen.out
#SBATCH --mem=40000


python3 -B WheelGen.py

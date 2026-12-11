#!/bin/bash
#SBATCH -A dlav01
#SBATCH -J vla_eval_100k
#SBATCH -p gpu2dq
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /ari/users/eodubek/VLA_Project/outputs/eval_100k_%j.out
#SBATCH -e /ari/users/eodubek/VLA_Project/outputs/eval_100k_%j.err

echo "🚀 Starting OpenVLA 100k Checked Closed-Loop Evaluation Suite (2000 Max Steps): $(date)"

eval "$(conda shell.bash hook)"
conda activate vla_env

export LD_LIBRARY_PATH=/ari/users/eodubek/.conda/envs/vla_env/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/lib64:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl

python -u /ari/users/eodubek/VLA_Project/eval_closed_loop_lora.py

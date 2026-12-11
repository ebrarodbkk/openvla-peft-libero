#!/bin/bash
#SBATCH -A dlav01
#SBATCH -J vla_lora_100k
#SBATCH -p gpu2dq
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH -o /ari/users/eodubek/VLA_Project/outputs/train_100k_%j.out
#SBATCH -e /ari/users/eodubek/VLA_Project/outputs/train_100k_%j.err

echo "🏋️‍♂️ Starting OpenVLA LoRA 100k Steps Training Marathon: $(date)"

eval "$(conda shell.bash hook)"
conda activate vla_env

export LD_LIBRARY_PATH=/ari/users/eodubek/.conda/envs/vla_env/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/lib64:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# 100k kodumuzu tetikliyoruz
python -u /ari/users/eodubek/VLA_Project/train_lora_100k.py

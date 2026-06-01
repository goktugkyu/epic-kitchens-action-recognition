#!/bin/bash -l

#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --job-name=cut_P03_P05
#SBATCH --output=/scratch/leuven/380/vsc38043/logs/cut_P03_P05_%A_%a.out
#SBATCH --array=0-2

module load cluster/wice/interactive
source ~/.bashrc
conda activate rd_lab

cd /data/leuven/380/vsc38043/kitchen

mkdir -p /scratch/leuven/380/vsc38043/logs
mkdir -p /scratch/leuven/380/vsc38043/clips_all

participants=("P03" "P04" "P05")
PARTICIPANT=${participants[$SLURM_ARRAY_TASK_ID]}

echo "Start cutting for participant: ${PARTICIPANT}"

python cut.py \
  --csv_path annotations/EPIC_100_train.csv \
  --raw_dir videos_640x360 \
  --output_dir /scratch/leuven/380/vsc38043/clips_all \
  --participant "${PARTICIPANT}"

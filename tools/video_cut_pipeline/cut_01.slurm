#!/bin/bash -l

#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --job-name=cut_P01
#SBATCH --output=/scratch/leuven/380/vsc38043/logs/cut_P01_%j.out

module load cluster/wice/interactive
source ~/.bashrc
conda activate rd_lab

cd /data/leuven/380/vsc38043/kitchen

python cut.py \
  --csv_path annotations/EPIC_100_train.csv \
  --raw_dir  videos_640x360 \
  --output_dir /scratch/leuven/380/vsc38043/clips_all \
  --participant P01

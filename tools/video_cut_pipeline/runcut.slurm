#!/bin/bash -l

#SBATCH --account=lp_edu_rdlab
#SBATCH --clusters=wice
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --job-name=cut_all
#SBATCH --output=logs/cut_all_%j.out

# Load the wice interactive environment
module load cluster/wice/interactive

# Activate the conda environment
# This environment must have pandas installed
conda activate rd_lab

# Change to the project directory 
cd "/data/leuven/380/vsc38043/kitchen"

# Create logs directory if it does not exist
mkdir -p logs

# Run the video cutting script
python cut.py \
    --csv_path annotations/EPIC_100_train.csv \
    --raw_dir videos_640x360 \
    --output_dir clips_all
    # Note: no --max_clips flag means cutting all clips

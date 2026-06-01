#!/bin/bash -l



#SBATCH --account=lp_edu_rdlab

#SBATCH --clusters=wice

#SBATCH --partition=interactive

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=4

#SBATCH --time=10:00:00

#SBATCH --job-name=filter_all_single

#SBATCH --output=/scratch/leuven/380/vsc38043/logs/filter_all_single_%j.out



# 1) activate C conda environment

source /data/leuven/380/vsc38043/miniconda3/bin/activate

conda activate rd_lab



# 2) From P01..P37

for IDX in $(seq -w 1 37); do

    PIN="P${IDX}"



    INPUT_DIR="/scratch/leuven/380/vsc38043/clips_all/${PIN}"

    OUTPUT_DIR="/scratch/leuven/380/vsc38043/slices_skip/${PIN}_filtered"



    echo "=== Processing ${PIN} ==="

    echo "INPUT_DIR=${INPUT_DIR}"

    echo "OUTPUT_DIR=${OUTPUT_DIR}"



    # Skip the File names that don't exist

    if [ ! -d "${INPUT_DIR}" ]; then

        echo "!!! ${INPUT_DIR} does not exist, skip"

        continue

    fi



    # Aviod double fliter

    if [ -f "${OUTPUT_DIR}/kept_slices.txt" ]; then

        echo "=== Skipping ${PIN} (already processed) ==="

        continue

    fi



    mkdir -p "${OUTPUT_DIR}"



    python /scratch/leuven/380/vsc38043/clips_all/filter_slices.py --input_dir "${INPUT_DIR}" --output_dir "${OUTPUT_DIR}" --min_duration 1.0



    echo "=== Done ${PIN} ==="

    echo ""

done



echo "=== ALL DONE ==="



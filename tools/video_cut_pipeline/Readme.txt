# Video Cutting Pipeline (EPIC-KITCHENS)

This folder contains the scripts used to split raw videos into clips
and clean the clips before training.

## 1. Video splitting
- `cut.py`: Split raw videos into action-level clips using annotations(the csv file and timestamps).
- `runcut.slurm`: Main SLURM script used to run `cut.py` on the HPC cluster.
- `cut_01.slurm`: Example SLURM script for single Pxx video cutting.
- `cut_03-05.slurm`: Example SLURM script for parallel Pxxs videos cutting.

Clips are saved under `clips_all/Pxx/`.

## 2. Post-processing (optional but recommended)
- `post_process/filter_slices.py`: Remove clips that are too short (<1s) or unreadable.
- `post_process/filter_csv_by_videoid.py`: Filter the training CSV to keep only valid clips.

Clips are saved under `slice_all/Pxx/`

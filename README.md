Group 8 – Code Submission

This repository contains the full code used for our EPIC-KITCHENS-100 action recognition project, including data preprocessing, training, evaluation, and Codabench submission generation.
The project is built on top of MMAction2 and implements separate verb and noun classification models using the X3D-S architecture, later combined into action predictions.

Due to dataset size and copyright restrictions, video data and MMAction2 source code are not included. Instructions to reproduce the results are provided below.

1. Repository Structure

R&D_Project/
│
├── configs/                     # Training configurations (MMAction2 style)
│   ├── x3d_s_epic_rgb_verbs_clips.py
│   ├── x3d_s_epic_rgb_nouns_clips_unweighted.py
│   └── x3d_s_epic_rgb_nouns_clips_balanced.py
│
├── src/
│   └── epic_segment_dataset.py  # Custom datasets & segment-aware sampler
│
├── tools/
│   ├── video_cut_pipeline/      # Scripts to slice raw EPIC videos into clips
│   ├── eval_action_acc_clips.py # Verb/Noun/Action accuracy evaluation
│   └── make_codabench_submission_dual_segment.py
│
├── epic-kitchens-data/
│   └── annotations/             # CSVs & text annotations (included)
│
├── logs/                         # Training logs (for reference)
│
├── mmaction2/                    # (EMPTY / NOT INCLUDED – see note below)
│
├── requirements.txt
└── README.md

2. External Dependencies (Not Included)
2.1 MMAction2 (Required)

This project depends on MMAction2, but the framework itself is not included due to size and complexity.

You must install MMAction2 separately:

git clone https://github.com/open-mmlab/mmaction2.git
cd mmaction2
pip install -v -e .

The project expects mmaction2 to be available in PYTHONPATH.

2.2 EPIC-KITCHENS-100 Videos (Required, Not Included)

The following folders are empty by design and must be populated by the user:

epic-kitchens-data/
├── epic-videos_clips_640x360/
└── videos_640x360/


Because Raw videos are extremely large (dozens of GB) and the EPIC-KITCHENS dataset is copyrighted.

You can download the data directly from EPIC-KITCHENS:

https://epic-kitchens.github.io/

We were given a reduced resolution version for this project.

3. Data Preparation Pipeline
Step 1 — Download Raw Videos

    Download the official EPIC-KITCHENS-100 videos (tar archives) and extract them into:

    epic-kitchens-data/videos_640x360/

Step 2 — Slice Videos into Clips

    Training uses pre-sliced clips, not full videos.

    To generate clips, run the scripts inside:

    tools/video_cut_pipeline/


This pipeline:

    Reads EPIC annotation CSVs

    Extracts temporal segments

    Writes short RGB clips to:

    epic-kitchens-data/epic-videos_clips_640x360/


⚠️ This step is mandatory before training.

4. Custom Dataset & Sampling
src/epic_segment_dataset.py

    This file implements:

    EpicClipVerbDataset

    EpicClipNounDataset

    EpicSegmentVideoDataset

    SegmentSampleFrames (custom segment-aware sampler)

Key features:

    Converts EPIC’s 1-based inclusive frame indices → 0-based

    Ensures sampling happens inside the action segment

    Prevents Decord from sampling frames outside the annotated action window

    This file must be present for both training and inference.

5. Model Architecture

We train two independent X3D-S models:

Backbone

    X3D-S (efficient 3D CNN)

    Temporal kernel learns motion implicitly

Parameters:

    gamma_w – width scaling

    gamma_b – bottleneck expansion

    gamma_d – depth scaling

Classification Heads

    Separate heads for verbs (97 classes) and nouns (300 classes)

    Global spatio-temporal average pooling

    Fully connected layer (MLP head)

    Action Prediction

    Actions are not trained directly.
    At inference time:

    Verb and noun logits are produced separately

    Action correctness = both verb & noun correct

6. Training

All training is driven by MMAction2 config files in:

configs/


Example (verbs):

python mmaction2/tools/train.py \
  configs/x3d_s_epic_rgb_verbs_clips.py


Example (nouns):

python mmaction2/tools/train.py \
  configs/x3d_s_epic_rgb_nouns_clips_unweighted.py

Balanced Training (Optional Experiment)

    Implemented via:

        ClassBalancedDataset

        Inverse-frequency class weights

    Config:

        x3d_s_epic_rgb_nouns_clips_balanced.py

7. Evaluation

    Verb / Noun / Action Accuracy

    To compute action accuracy (verb + noun) on validation clips:

    python tools/eval_action_acc_clips.py \
    <verb_config> <verb_ckpt> \
    <noun_config> <noun_ckpt> \
    --csv epic-kitchens-data/annotations/train_clips_all_kept_only_clean_val.csv


Outputs:

Verb Top-1 accuracy

Noun Top-1 accuracy

Action Top-1 accuracy

8. Codabench Submission

    To generate the Codabench submission.pt file:

    python tools/make_codabench_submission_dual_segment.py \
    <verb_config> <verb_ckpt> \
    <noun_config> <noun_ckpt>


    The output format strictly follows Codabench requirements:

    [
    {
        "narration_id": str,
        "verb_output": torch.FloatTensor(97),
        "noun_output": torch.FloatTensor(300)
    },
    ...
    ]

9. Reproducibility Notes

Random seeds are fixed in configs where applicable

Deterministic behavior is not guaranteed due to GPU operations

Exact results may vary slightly depending on hardware

10. GenAI usage

GenAI was generally used to produce and correct the code for this project.


# EPIC-KITCHENS-100 Action Recognition Pipeline

This repository contains the code used for our EPIC-KITCHENS-100 action recognition project, including data preprocessing, training, evaluation, and Codabench submission generation.

The project is built on top of **MMAction2** and implements separate **verb** and **noun** classification models using the **X3D-S** architecture. The verb and noun predictions are later combined into action predictions.

Due to dataset size and copyright restrictions, the EPIC-KITCHENS video data and MMAction2 source code are **not included** in this repository. Reproduction instructions are provided below.

---

## Repository Structure

```text
R&D_Project/
│
├── configs/                     # Training configurations (MMAction2 style)
│   ├── x3d_s_epic_rgb_verbs_clips.py
│   ├── x3d_s_epic_rgb_nouns_clips_unweighted.py
│   └── x3d_s_epic_rgb_nouns_clips_balanced.py
│
├── src/
│   └── epic_segment_dataset.py  # Custom datasets and segment-aware sampler
│
├── tools/
│   ├── video_cut_pipeline/      # Scripts to slice raw EPIC videos into clips
│   ├── eval_action_acc_clips.py # Verb/Noun/Action accuracy evaluation
│   └── make_codabench_submission_dual_segment.py
│
├── epic-kitchens-data/
│   └── annotations/             # CSV and text annotations
│
├── logs/                        # Training logs for reference
│
├── mmaction2/                   # Empty / not included; see setup notes
│
├── requirements.txt
└── README.md
```

---

## External Dependencies

### MMAction2

This project depends on MMAction2, but the framework itself is not included due to size and complexity.

Install MMAction2 separately:

```bash
git clone https://github.com/open-mmlab/mmaction2.git
cd mmaction2
pip install -v -e .
```

The project expects `mmaction2` to be available in `PYTHONPATH`.

### EPIC-KITCHENS-100 Videos

The following folders are empty by design and must be populated by the user:

```text
epic-kitchens-data/
├── epic-videos_clips_640x360/
└── videos_640x360/
```

Raw videos are extremely large and the EPIC-KITCHENS dataset is copyrighted. For this reason, videos are not included in this repository.

The dataset can be downloaded from the official EPIC-KITCHENS website:

https://epic-kitchens.github.io/

For this project, we used a reduced-resolution version of the dataset.

---

## Data Preparation Pipeline

### Step 1 — Download Raw Videos

Download the EPIC-KITCHENS-100 videos and extract them into:

```text
epic-kitchens-data/videos_640x360/
```

### Step 2 — Slice Videos into Clips

Training uses pre-sliced action clips rather than full videos.

To generate clips, run the scripts inside:

```text
tools/video_cut_pipeline/
```

This pipeline:

* Reads EPIC annotation CSV files
* Extracts temporal action segments
* Writes short RGB clips to:

```text
epic-kitchens-data/epic-videos_clips_640x360/
```

This step is required before training.

---

## Custom Dataset and Sampling

The custom dataset logic is implemented in:

```text
src/epic_segment_dataset.py
```

This file implements:

* `EpicClipVerbDataset`
* `EpicClipNounDataset`
* `EpicSegmentVideoDataset`
* `SegmentSampleFrames`

Key features:

* Converts EPIC’s 1-based inclusive frame indices to 0-based indices
* Ensures sampling happens inside the annotated action segment
* Prevents Decord from sampling frames outside the action window
* Supports both training and inference workflows

---

## Model Architecture

We train two independent X3D-S models:

* One model for verb classification
* One model for noun classification

### Backbone

The models use the **X3D-S** backbone, an efficient 3D convolutional neural network for video action recognition.

Relevant scaling parameters include:

* `gamma_w` — width scaling
* `gamma_b` — bottleneck expansion
* `gamma_d` — depth scaling

### Classification Heads

The classification heads use:

* Global spatio-temporal average pooling
* Fully connected classification layer
* Separate output spaces for:

  * 97 verb classes
  * 300 noun classes

### Action Prediction

Actions are not trained directly. Instead, at inference time:

1. Verb logits are produced by the verb model.
2. Noun logits are produced by the noun model.
3. Action correctness is evaluated as correct only when both the predicted verb and noun are correct.

---

## Training

All training is driven by MMAction2 config files in:

```text
configs/
```

Example command for verb training:

```bash
python mmaction2/tools/train.py \
  configs/x3d_s_epic_rgb_verbs_clips.py
```

Example command for noun training:

```bash
python mmaction2/tools/train.py \
  configs/x3d_s_epic_rgb_nouns_clips_unweighted.py
```

### Balanced Noun Training

An optional balanced-training experiment is included using:

* `ClassBalancedDataset`
* Inverse-frequency class weights

Config file:

```text
configs/x3d_s_epic_rgb_nouns_clips_balanced.py
```

---

## Evaluation

To compute verb, noun, and action accuracy on validation clips:

```bash
python tools/eval_action_acc_clips.py \
  <verb_config> <verb_ckpt> \
  <noun_config> <noun_ckpt> \
  --csv epic-kitchens-data/annotations/train_clips_all_kept_only_clean_val.csv
```

The script reports:

* Verb Top-1 accuracy
* Noun Top-1 accuracy
* Action Top-1 accuracy

---

## Codabench Submission

To generate the Codabench `submission.pt` file:

```bash
python tools/make_codabench_submission_dual_segment.py \
  <verb_config> <verb_ckpt> \
  <noun_config> <noun_ckpt>
```

The output format follows the Codabench requirements:

```python
[
    {
        "narration_id": str,
        "verb_output": torch.FloatTensor(97),
        "noun_output": torch.FloatTensor(300),
    },
    ...
]
```

---

## Reproducibility Notes

* Random seeds are fixed in config files where applicable.
* Fully deterministic behavior is not guaranteed due to GPU operations.
* Exact results may vary depending on hardware, CUDA/cuDNN versions, and dependency versions.
* Dataset files, video clips, model checkpoints, and large training outputs are excluded from this repository.

---

## GenAI Usage

Generative AI tools were used to support code development, debugging, documentation, and refactoring during this project. All generated or assisted code was reviewed, tested, and adapted for the project requirements.

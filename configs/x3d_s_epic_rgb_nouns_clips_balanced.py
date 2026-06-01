# EPIC-KITCHENS-100 (mini, NOUNS, CLIPS, class-balanced) – X3D-S, 13x6x1 RGB

default_scope = 'mmaction'

_base_ = [
    '../../_base_/models/x3d.py',
    '../../_base_/default_runtime.py',
]

custom_imports = dict(
    imports=['epic_segment_dataset'],  # EpicClipNounDataset lives here
    allow_failed_imports=False,
)

import numpy as np

# -----------------
# Paths & dataset
# -----------------

dataset_type = 'EpicClipNounDataset'

# Pre-sliced clips on scratch
data_root = '/scratch/leuven/380/vsc38053/epic-videos_clips_640x360'
data_root_val = data_root

# Train / Val split CSVs produced by make_train_val_split.py
ann_file_train = (
    '/data/leuven/380/vsc38053/RD_Project/'
    'epic-kitchens-data/annotations/train_clips_all_kept_only_clean_train.csv'
)
ann_file_val = (
    '/data/leuven/380/vsc38053/RD_Project/'
    'epic-kitchens-data/annotations/train_clips_all_kept_only_clean_val.csv'
)
ann_file_test = ann_file_val  # we can reuse val list for test if needed

# -----------------
# Class weights (long-tail nouns)
# -----------------

# Makes sure you created this file with 300 weights (one per noun id)
class_weights = np.load(
    '/data/leuven/380/vsc38053/RD_Project/noun_class_weights.npy'
).astype('float32').tolist()

# -----------------
# Model (X3D-S) – noun classification
# -----------------

model = dict(
    type='Recognizer3D',
    backbone=dict(
        type='X3D',
        gamma_w=1.0,
        gamma_b=2.25,
        gamma_d=2.2,
    ),
    cls_head=dict(
        type='X3DHead',
        in_channels=432,
        num_classes=300,  # 300 EPIC noun classes
        spatial_type='avg',
        dropout_ratio=0.5,
        fc1_bias=False,
        average_clips='prob',
        loss_cls=dict(
            type='CrossEntropyLoss',
            loss_weight=1.0,
            class_weight=class_weights,
        ),
    ),
    data_preprocessor=dict(
        type='ActionDataPreprocessor',
        mean=[114.75, 114.75, 114.75],
        std=[57.38, 57.38, 57.38],
        format_shape='NCTHW',
    ),
    train_cfg=None,
    test_cfg=None,
)

# -----------------
# Pipelines
# -----------------

train_pipeline = [
    dict(type='DecordInit'),
    dict(type='SampleFrames', clip_len=13, frame_interval=6, num_clips=1),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 182)),  # short side = 182
    dict(
        type='RandomResizedCrop',
        area_range=(0.8, 1.0),
        aspect_ratio_range=(3 / 4, 4 / 3),
    ),
    dict(type='Resize', scale=(182, 182), keep_ratio=False),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs'),
]

val_pipeline = [
    dict(type='DecordInit'),
    dict(type='SampleFrames', clip_len=13, frame_interval=6, num_clips=1),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 182)),
    dict(type='CenterCrop', crop_size=182),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs'),
]

test_pipeline = [
    dict(type='DecordInit'),
    dict(type='SampleFrames', clip_len=13, frame_interval=6, num_clips=1),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 182)),
    dict(type='ThreeCrop', crop_size=182),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs'),
]

# -----------------
# Dataloaders
# -----------------

train_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='ClassBalancedDataset',
        oversample_thr=0.005,  # oversample rare nouns a bit
        dataset=dict(
            type=dataset_type,
            ann_file=ann_file_train,
            data_prefix=dict(video=data_root),
            pipeline=train_pipeline,
        ),
    ),
)

val_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_val,
        data_prefix=dict(video=data_root_val),
        pipeline=val_pipeline,
        test_mode=True,
    ),
)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_test,
        data_prefix=dict(video=data_root_val),
        pipeline=test_pipeline,
        test_mode=True,
    ),
)

# -----------------
# Evaluators
# -----------------

# AccMetric for classification: will give top-1/top-5 and mean class acc
val_evaluator = dict(type='AccMetric')
test_evaluator = val_evaluator

# -----------------
# Training loop & optimizer
# -----------------


train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=24,
    val_begin=1,
    val_interval=1,
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    optimizer=dict(
        type='SGD',
        lr=0.01,  # 1 GPU
        momentum=0.9,
        weight_decay=0.0001,
    ),
    clip_grad=dict(max_norm=40, norm_type=2),
)

param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        by_epoch=True,
        T_max=24,   
        eta_min=0.0,
    ),
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=True,
        interval=1,        # save every epoch
        save_last=True,
        max_keep_ckpts=5,
    ),
    logger=dict(type='LoggerHook', interval=20),
)

work_dir = './work_dirs/x3d_s_epic_rgb_nouns_clips_balanced'

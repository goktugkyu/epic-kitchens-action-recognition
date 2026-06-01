import argparse
import os

import torch
from torch.utils.data import DataLoader

# IMPORTANT: registers your custom dataset + SegmentSampleFrames
import epic_segment_dataset  # noqa: F401

from mmaction.utils import register_all_modules
register_all_modules(init_default_scope=True)

from mmengine.config import Config
from mmengine.runner import set_random_seed
from mmengine.dataset import pseudo_collate

from mmaction.apis import init_recognizer
from mmaction.registry import DATASETS





def parse_args():
    p = argparse.ArgumentParser(
        description="Generate Codabench submission.pt using separate verb & noun models"
    )
    p.add_argument("verb_config")
    p.add_argument("verb_checkpoint")
    p.add_argument("noun_config")
    p.add_argument("noun_checkpoint")

    p.add_argument(
        "--val-ann",
        default="/data/leuven/380/vsc38053/RD_Project/epic-kitchens-data/annotations/epic_rgb_val_segments_narr.txt",
    )
    p.add_argument("--out", default="submission.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--expected-num-verbs", type=int, default=97)
    p.add_argument("--expected-num-nouns", type=int, default=300)
    return p.parse_args()


def build_val_dataset_and_loader(ann_file, batch_size, num_workers):
    # Your ann file already has ABSOLUTE video paths -> don't prefix anything.
    data_prefix = dict(video="")

    # IMPORTANT: SegmentSampleFrames reads segment_start/segment_total_frames
    val_pipeline = [
        dict(type="DecordInit"),
        dict(type="SegmentSampleFrames", clip_len=13, frame_interval=6, num_clips=1, test_mode=True),
        dict(type="DecordDecode"),
        dict(type="Resize", scale=(-1, 182)),
        dict(type="CenterCrop", crop_size=182),
        dict(type="FormatShape", input_format="NCTHW"),
        dict(
            type="PackActionInputs",
            meta_keys=(
                "filename",
                "narration_id",
                "start_index",
                "segment_frames",
                "frame_inds",
            ),
        ),
    ]

    dataset = DATASETS.get("EpicSegmentVideoDataset")(
        ann_file=ann_file,
        data_prefix=data_prefix,
        pipeline=val_pipeline,
        test_mode=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=pseudo_collate,
    )
    return dataset, loader


def load_narration_ids(ann_file):
    out = []
    with open(ann_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"Expected 6 fields, got {len(parts)}: {line}")
            out.append(parts[5])  # narration_id
    return out


def get_logits(res):
    if hasattr(res, "pred_score"):
        logits = res.pred_score
    elif isinstance(res, dict) and "pred_scores" in res:
        logits = res["pred_scores"]
    elif isinstance(res, dict) and "scores" in res:
        logits = res["scores"]
    else:
        raise RuntimeError(f"Cannot find logits in result type {type(res)}")

    logits = torch.as_tensor(logits)
    if logits.dim() == 2 and logits.size(0) == 1:
        logits = logits.squeeze(0)
    if logits.dim() != 1:
        raise RuntimeError(f"Expected 1D logits, got {tuple(logits.shape)}")
    return logits


def pad_or_crop(x, length):
    x = x.to(torch.float32).cpu()
    if x.numel() < length:
        x = torch.cat([x, torch.zeros(length - x.numel(), dtype=torch.float32)])
    else:
        x = x[:length]
    return x


def main():
    args = parse_args()
    set_random_seed(args.seed, deterministic=False)

    print("VAL ANN:", os.path.abspath(args.val_ann))
    print("VERB CKPT:", os.path.abspath(args.verb_checkpoint))
    print("NOUN CKPT:", os.path.abspath(args.noun_checkpoint))

    verb_cfg = Config.fromfile(args.verb_config)
    noun_cfg = Config.fromfile(args.noun_config)

    verb_model = init_recognizer(verb_cfg, args.verb_checkpoint, device=args.device)
    noun_model = init_recognizer(noun_cfg, args.noun_checkpoint, device=args.device)
    verb_model.eval()
    noun_model.eval()

    dataset, loader = build_val_dataset_and_loader(
        args.val_ann, args.batch_size, args.num_workers
    )

    narration_ids = load_narration_ids(args.val_ann)
    if len(narration_ids) != len(dataset):
        print("WARNING: len(narration_ids) != len(dataset). Using min().")
    N = min(len(narration_ids), len(dataset))
    print("VAL SAMPLES:", N)

    preds = []
    processed = 0

    for batch in loader:
        with torch.no_grad():
            vr = verb_model.test_step(batch)
            nr = noun_model.test_step(batch)

        for j in range(len(vr)):
            if processed >= N:
                break

            v = pad_or_crop(get_logits(vr[j]), args.expected_num_verbs)
            n = pad_or_crop(get_logits(nr[j]), args.expected_num_nouns)

            preds.append(
                dict(
                    narration_id=str(narration_ids[processed]),
                    verb_output=v,
                    noun_output=n,
                )
            )
            processed += 1

        if processed % 200 == 0:
            print(f"Processed {processed}/{N} ({100.0*processed/N:.1f}%)")

    print("Total predictions:", len(preds))
    torch.save(preds, args.out)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()

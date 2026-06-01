import argparse, os, csv
import torch
from torch.utils.data import DataLoader

import epic_segment_dataset  # registers your custom stuff if needed
from mmaction.utils import register_all_modules
register_all_modules(init_default_scope=True)

from mmengine.config import Config
from mmengine.runner import set_random_seed
from mmengine.dataset import pseudo_collate
from mmaction.apis import init_recognizer
from mmaction.registry import DATASETS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("verb_config")
    p.add_argument("verb_ckpt")
    p.add_argument("noun_config")
    p.add_argument("noun_ckpt")
    p.add_argument("--csv", required=True, help="CSV with participant_id, video_id, verb_class, noun_class")
    p.add_argument("--clips-root", default="/scratch/leuven/380/vsc38053/epic-videos_clips_640x360")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_loader_from_csv(csv_path, clips_root, batch_size, num_workers):
    # Minimal dataset-like list (we’ll feed into a simple BaseActionDataset via a tiny wrapper)
    samples = []
    with open(csv_path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            pid = row["participant_id"].strip()
            vid = row["video_id"].strip()
            verb = int(row["verb_class"])
            noun = int(row["noun_class"])
            filename = os.path.join(clips_root, pid, vid + ".mp4")
            samples.append((filename, verb, noun))

    # Use MMACTION's VideoDataset for convenience
    # We'll make an ann_file on the fly (space-separated): path label
    # But we need BOTH labels -> easiest: keep them in metainfo via a custom dataset.
    from mmaction.datasets.base import BaseActionDataset
    from mmaction.registry import DATASETS

    @DATASETS.register_module()
    class _TmpVerbNounClipDataset(BaseActionDataset):
        def __init__(self, data_list, pipeline, **kwargs):
            self._data_list = data_list
            super().__init__(ann_file="", pipeline=pipeline, **kwargs)

        def load_data_list(self):
            out = []
            for fn, verb, noun in self._data_list:
                out.append(dict(
                    filename=fn,
                    label=verb,            # dummy label field (verb)
                    verb_gt=verb,
                    noun_gt=noun,
                ))
            return out

    pipeline = [
        dict(type="DecordInit"),
        dict(type="SampleFrames", clip_len=13, frame_interval=6, num_clips=1, test_mode=True),
        dict(type="DecordDecode"),
        dict(type="Resize", scale=(-1, 182)),
        dict(type="CenterCrop", crop_size=182),
        dict(type="FormatShape", input_format="NCTHW"),
        dict(type="PackActionInputs", meta_keys=("filename", "verb_gt", "noun_gt")),
    ]

    ds = _TmpVerbNounClipDataset(data_list=samples, pipeline=pipeline, test_mode=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=pseudo_collate)
    return ds, loader


def get_logits(res):
    if hasattr(res, "pred_score"):
        x = res.pred_score
    elif isinstance(res, dict) and "pred_scores" in res:
        x = res["pred_scores"]
    elif isinstance(res, dict) and "scores" in res:
        x = res["scores"]
    else:
        raise RuntimeError(f"Can't find logits in {type(res)}")
    x = torch.as_tensor(x)
    if x.ndim == 2 and x.shape[0] == 1:
        x = x[0]
    return x


def main():
    args = parse_args()
    set_random_seed(args.seed, deterministic=False)

    verb_cfg = Config.fromfile(args.verb_config)
    noun_cfg = Config.fromfile(args.noun_config)

    verb_model = init_recognizer(verb_cfg, args.verb_ckpt, device=args.device).eval()
    noun_model = init_recognizer(noun_cfg, args.noun_ckpt, device=args.device).eval()

    ds, loader = build_loader_from_csv(args.csv, args.clips_root, args.batch_size, args.num_workers)

    verb_ok = noun_ok = action_ok = 0
    total = 0

    for batch in loader:
        with torch.no_grad():
            vr = verb_model.test_step(batch)
            nr = noun_model.test_step(batch)

        metas = [s.metainfo for s in batch["data_samples"]]
        for j in range(len(vr)):
            v_pred = int(get_logits(vr[j]).argmax())
            n_pred = int(get_logits(nr[j]).argmax())
            v_gt = int(metas[j]["verb_gt"])
            n_gt = int(metas[j]["noun_gt"])

            verb_ok += (v_pred == v_gt)
            noun_ok += (n_pred == n_gt)
            action_ok += ((v_pred == v_gt) and (n_pred == n_gt))
            total += 1

    print(f"N={total}")
    print(f"Verb top1:   {100.0*verb_ok/total:.2f}%")
    print(f"Noun top1:   {100.0*noun_ok/total:.2f}%")
    print(f"Action top1: {100.0*action_ok/total:.2f}%  (verb & noun both correct)")


if __name__ == "__main__":
    main()

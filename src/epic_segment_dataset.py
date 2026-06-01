import os
from typing import List, Dict
import csv
import numpy as np

from mmaction.datasets.base import BaseActionDataset
from mmaction.registry import DATASETS, TRANSFORMS


# ---------------------- SEGMENT DATASETS (for val submission) ----------------------

@DATASETS.register_module()
class EpicSegmentVideoDataset(BaseActionDataset):
    """EPIC-KITCHENS segment dataset using full videos + segment frame ranges.

    Annotation line format (space-separated):
        video_path start_frame stop_frame verb_id noun_id [narration_id]

    IMPORTANT:
      - EPIC CSV uses 1-based inclusive frame indices.
      - Decord/MMAction2 expects 0-based frame indices.
      - Therefore:
          start_index   = start_frame - 1
          segment_frames = stop_frame - start_frame + 1
    """

    def __init__(self, ann_file: str, data_prefix: Dict = dict(video=""), **kwargs) -> None:
        self.data_prefix = data_prefix
        super().__init__(ann_file=ann_file, **kwargs)

    def load_data_list(self) -> List[Dict]:
        data_list: List[Dict] = []

        with open(self.ann_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) == 6:
                    path, start_f, stop_f, _verb, _noun, narration_id = parts
                elif len(parts) == 5:
                    path, start_f, stop_f, _verb, _noun = parts
                    narration_id = None
                else:
                    raise ValueError(f"Expected 5 or 6 fields, got {len(parts)}: {line}")

                start_f = int(start_f)
                stop_f = int(stop_f)

                # Convert EPIC (1-based, inclusive) -> Decord/MMAction (0-based)
                start_index = max(start_f - 1, 0)

                # Segment length in frames (inclusive)
                seg_len = max(stop_f - start_f + 1, 1)

                if not os.path.isabs(path):
                    full_path = os.path.join(self.data_prefix.get("video", ""), path)
                else:
                    full_path = path

                sample = dict(
                    filename=full_path,
                    label=0,                    # dummy (not used in test_mode)
                    start_index=start_index,     # 0-based segment start
                    total_frames=seg_len,        # keep for compatibility
                    segment_frames=seg_len,      # <-- CHANGE #1: hard-guaranteed segment length
                )
                if narration_id is not None:
                    sample["narration_id"] = narration_id

                data_list.append(sample)

        print(f"[EpicSegmentVideoDataset] Loaded {len(data_list)} segments.")
        return data_list


@DATASETS.register_module()
class EpicSegmentNounDataset(BaseActionDataset):
    """Segment dataset for NOUN classification (if you ever use segments training)."""

    def __init__(self, ann_file: str, data_prefix: Dict = dict(video=""), **kwargs) -> None:
        self.data_prefix = data_prefix
        super().__init__(ann_file=ann_file, **kwargs)

    def load_data_list(self) -> List[Dict]:
        data_list: List[Dict] = []

        with open(self.ann_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) == 5:
                    path, start_f, stop_f, verb, noun = parts
                    narration_id = None
                elif len(parts) == 6:
                    path, start_f, stop_f, verb, noun, narration_id = parts
                else:
                    raise ValueError(f"Expected 5 or 6 fields, got {len(parts)}: {line}")

                start_f = int(start_f)
                stop_f = int(stop_f)
                verb = int(verb)
                noun = int(noun)

                start_index = max(start_f - 1, 0)
                seg_len = max(stop_f - start_f + 1, 1)

                if not os.path.isabs(path):
                    full_path = os.path.join(self.data_prefix.get("video", ""), path)
                else:
                    full_path = path

                sample = dict(
                    filename=full_path,
                    label=noun,
                    start_index=start_index,
                    total_frames=seg_len,
                    segment_frames=seg_len,   # <-- also add for safety
                    verb_label=verb,
                )
                if narration_id is not None:
                    sample["narration_id"] = narration_id

                data_list.append(sample)

        print(f"[EpicSegmentNounDataset] Loaded {len(data_list)} segments.")
        return data_list


@DATASETS.register_module()
class EpicSegmentVerbDataset(BaseActionDataset):
    """Segment dataset for VERB classification (if you ever use segments training)."""

    def __init__(self, ann_file: str, data_prefix: Dict = dict(video=""), **kwargs) -> None:
        self.data_prefix = data_prefix
        super().__init__(ann_file=ann_file, **kwargs)

    def load_data_list(self) -> List[Dict]:
        data_list: List[Dict] = []

        with open(self.ann_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) == 5:
                    path, start_f, stop_f, verb, noun = parts
                    narration_id = None
                elif len(parts) == 6:
                    path, start_f, stop_f, verb, noun, narration_id = parts
                else:
                    raise ValueError(f"Expected 5 or 6 fields, got {len(parts)}: {line}")

                start_f = int(start_f)
                stop_f = int(stop_f)
                verb = int(verb)
                noun = int(noun)

                start_index = max(start_f - 1, 0)
                seg_len = max(stop_f - start_f + 1, 1)

                if not os.path.isabs(path):
                    full_path = os.path.join(self.data_prefix.get("video", ""), path)
                else:
                    full_path = path

                sample = dict(
                    filename=full_path,
                    label=verb,
                    start_index=start_index,
                    total_frames=seg_len,
                    segment_frames=seg_len,  # <-- also add for safety
                    noun_label=noun,
                )
                if narration_id is not None:
                    sample["narration_id"] = narration_id

                data_list.append(sample)

        print(f"[EpicSegmentVerbDataset] Loaded {len(data_list)} segments.")
        return data_list


# ---------------------- SEGMENT SAMPLER (CRITICAL) ----------------------

@TRANSFORMS.register_module()
class SegmentSampleFrames:
    """Sample frames inside the segment [start_index, start_index + segment_frames - 1].

    start_index is 0-based (we convert in dataset),
    so we add start_index directly (NOT start_index-1).
    """

    def __init__(
        self,
        clip_len: int,
        frame_interval: int = 1,
        num_clips: int = 1,
        test_mode: bool = False
    ) -> None:
        self.clip_len = clip_len
        self.frame_interval = frame_interval
        self.num_clips = num_clips
        self.test_mode = test_mode

    def __call__(self, results: Dict) -> Dict:
        start = int(results.get("start_index", 0))  # 0-based

        # <-- CHANGE #2: prefer segment_frames (never let Decord overwrite this)
        num_frames = int(results.get("segment_frames", results.get("total_frames", 0)))

        clip_len = self.clip_len
        frame_interval = self.frame_interval
        ori_clip_len = clip_len * frame_interval

        if num_frames <= 0:
            frame_inds = np.zeros((clip_len,), dtype=np.int32)
        else:
            if not self.test_mode:
                offset = np.random.randint(0, max(num_frames - ori_clip_len + 1, 1)) if num_frames > ori_clip_len else 0
            else:
                offset = (num_frames - ori_clip_len) // 2 if num_frames > ori_clip_len else 0

            frame_inds = offset + np.arange(0, ori_clip_len, frame_interval)
            frame_inds = np.clip(frame_inds, 0, max(num_frames - 1, 0))

            # segment-relative -> video frame indices (0-based)
            frame_inds = frame_inds + start

        results["frame_inds"] = frame_inds.astype(np.int32)
        results["clip_len"] = clip_len
        results["frame_interval"] = frame_interval
        results["num_clips"] = self.num_clips
        return results


# ---------------------- CLIP DATASETS (unchanged) ----------------------

@DATASETS.register_module()
class EpicClipNounDataset(BaseActionDataset):
    def __init__(self,
                 ann_file: str,
                 data_prefix: Dict = dict(video=""),
                 participant_key: str = "participant_id",
                 video_id_key: str = "video_id",
                 noun_key: str = "noun_class",
                 **kwargs) -> None:
        self.data_prefix = data_prefix
        self.participant_key = participant_key
        self.video_id_key = video_id_key
        self.noun_key = noun_key
        super().__init__(ann_file=ann_file, **kwargs)

    def load_data_list(self) -> List[Dict]:
        data_list: List[Dict] = []

        root = self.data_prefix.get("video", "") or "/scratch/leuven/380/vsc38053/epic-videos_clips_640x360"
        if not os.path.isabs(root):
            root = os.path.abspath(root)

        with open(self.ann_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                participant = row[self.participant_key].strip()
                video_id = row[self.video_id_key].strip()
                noun = int(row[self.noun_key])

                filename = os.path.join(root, participant, video_id + ".mp4")
                sample = dict(filename=filename, label=noun)

                if "narration_id" in row and row["narration_id"]:
                    sample["narration_id"] = row["narration_id"].strip()

                data_list.append(sample)

        print(f"[EpicClipNounDataset] Loaded {len(data_list)} clips.")
        return data_list

    def get_cat_ids(self, idx: int):
        return [int(self.get_data_info(idx)["label"])]


@DATASETS.register_module()
class EpicClipVerbDataset(BaseActionDataset):
    def __init__(self,
                 ann_file: str,
                 data_prefix: Dict = dict(video=""),
                 participant_key: str = "participant_id",
                 video_id_key: str = "video_id",
                 verb_key: str = "verb_class",
                 **kwargs) -> None:
        self.data_prefix = data_prefix
        self.participant_key = participant_key
        self.video_id_key = video_id_key
        self.verb_key = verb_key
        super().__init__(ann_file=ann_file, **kwargs)

    def load_data_list(self) -> List[Dict]:
        data_list: List[Dict] = []

        root = self.data_prefix.get("video", "") or "/scratch/leuven/380/vsc38053/epic-videos_clips_640x360"
        if not os.path.isabs(root):
            root = os.path.abspath(root)

        with open(self.ann_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                participant = row[self.participant_key].strip()
                video_id = row[self.video_id_key].strip()
                verb = int(row[self.verb_key])

                filename = os.path.join(root, participant, video_id + ".mp4")
                sample = dict(filename=filename, label=verb)

                if "narration_id" in row and row["narration_id"]:
                    sample["narration_id"] = row["narration_id"].strip()

                data_list.append(sample)

        print(f"[EpicClipVerbDataset] Loaded {len(data_list)} clips.")
        return data_list

    def get_cat_ids(self, idx: int):
        return [int(self.get_data_info(idx)["label"])]

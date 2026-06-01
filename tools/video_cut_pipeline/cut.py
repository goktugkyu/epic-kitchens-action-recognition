# cut.py
import os
import argparse
import pandas as pd
import subprocess


def get_video_path(raw_root, video_id):
    """
    根据 video_id 构造真正的视频路径。
    假设目录结构为：raw_root / P01 / P01_01.MP4
    """
    participant = video_id.split("_")[0]  # P01_01 -> P01

    cand1 = os.path.join(raw_root, participant, video_id + ".MP4")
    cand2 = os.path.join(raw_root, participant, video_id + ".mp4")

    if os.path.exists(cand1):
        return cand1
    if os.path.exists(cand2):
        return cand2
    return None


def cut_one_video(df_video, input_path, output_dir, video_id, max_clips=None):
    """
    对单个长视频（一个 video_id）按标注切成多个 clip。
    - 输出路径：output_dir / Pxx / {video_id}_a0001.MP4
    - 已经存在的 clip 会跳过
    - ffmpeg 出错时不会崩溃整个程序，只记录错误并继续下一个 action
    """
    df_video = df_video.reset_index(drop=True)

    if max_clips is not None:
        df_video = df_video.iloc[:max_clips]

    if not os.path.exists(input_path):
        print(f"[WARN] Video file not found, skip: {input_path}")
        return []

    print(f"\n=== Cutting video {video_id}, total actions = {len(df_video)} ===")

    new_rows = []

    # 为每个 participant 建一个子目录：clips_all/P01, clips_all/P02, ...
    participant = video_id.split("_")[0]    # e.g. P01
    participant_dir = os.path.join(output_dir, participant)
    os.makedirs(participant_dir, exist_ok=True)

    for i, row in df_video.iterrows():
        start = row["start_timestamp"]
        stop = row["stop_timestamp"]

        new_video_id = f"{video_id}_a{i+1:04d}"
        out_path = os.path.join(participant_dir, new_video_id + ".MP4")

        # 这个 clip 之前已经切过了，跳过
        if os.path.exists(out_path):
            print(f"[INFO] Clip exists, skip: {out_path}")
            continue

        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-ss", str(start),
            "-to", str(stop),
            "-c", "copy",
            out_path
        ]

        print("Cutting:", " ".join(cmd))

        # ▶▶ 关键改动：防止某个 clip 出错把整个脚本干崩
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] ffmpeg failed for {new_video_id}: {e}")
            # 把失败的 clip 记录下来，方便以后排查
            error_log = os.path.join(output_dir, "ffmpeg_failed_clips.txt")
            with open(error_log, "a") as f:
                f.write(f"{video_id},{new_video_id},{start},{stop}\n")
            # 跳过这个 action，继续下一个
            continue

        new_row = row.copy()
        new_row["video_id"] = new_video_id
        new_rows.append(new_row)

    return new_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", default="annotations/EPIC_100_train.csv")
    parser.add_argument("--raw_dir", default="videos_640x360",
                        help="Root dir containing P01, P02, ...")
    parser.add_argument("--output_dir", default="clips_all")
    parser.add_argument("--video_id", default=None,
                        help="If set, only cut this video ID (e.g., P01_01).")
    parser.add_argument("--participant", default=None,
                        help="If set, only cut videos whose id starts with this participant, e.g. P03.")
    parser.add_argument("--max_clips", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.csv_path)
    new_rows_all = []
    missing_ids = []

    # 情况 1：只切某一个 video_id（例如 P01_01）
    if args.video_id is not None:
        vid = args.video_id
        input_path = get_video_path(args.raw_dir, vid)
        if input_path is None:
            print(f"[WARN] No file found for {vid}")
        else:
            df_video = df[df["video_id"] == vid]
            rows = cut_one_video(df_video, input_path, args.output_dir,
                                 vid, args.max_clips)
            new_rows_all.extend(rows)

    # 情况 2：切一整个人 / 全部人
    else:
        csv_video_ids = sorted(df["video_id"].unique())

        # 如果指定了 participant（例如 P03），就只保留 P03_xx 这些
        if args.participant is not None:
            csv_video_ids = [vid for vid in csv_video_ids
                             if vid.startswith(args.participant)]
            print(f"Only cutting participant {args.participant}, #videos = {len(csv_video_ids)}")
        else:
            print(f"Cutting ALL participants, total video_id = {len(csv_video_ids)}")

        for vid in csv_video_ids:
            input_path = get_video_path(args.raw_dir, vid)
            if input_path is None:
                missing_ids.append(vid)
                continue

            df_video = df[df["video_id"] == vid].reset_index(drop=True)

            # ⚠ 原来这里有一段“检查是否已经全切完”的逻辑：
            # existing = [...]
            # if len(existing) >= len(df_video): skip
            # 但现在我们把 clips 放到了 clips_all/Pxx/ 里，
            # 再用 output_dir 根目录去数文件不再准确。
            # 而且 cut_one_video 里已经对单个 clip 做 exists 检查了，
            # 所以这里直接调用 cut_one_video 就够了，更简单不容易出错。

            rows = cut_one_video(df_video, input_path, args.output_dir,
                                 vid, args.max_clips)
            new_rows_all.extend(rows)

    # 写 missing 列表
    if missing_ids:
        missing_file = os.path.join(args.output_dir, "missing_video_ids.txt")
        with open(missing_file, "a") as f:  # 追加写入
            for vid in missing_ids:
                f.write(vid + "\n")
        print(f"\n缺失的视频 ID 已追加写入: {missing_file}  (本次新增 {len(missing_ids)} 个)")

    # 写 / 更新 train_clips_all.csv
    if new_rows_all:
        new_df = pd.DataFrame(new_rows_all)
        out_csv = os.path.join(args.output_dir, "train_clips_all.csv")

        if os.path.exists(out_csv):
            old_df = pd.read_csv(out_csv)
            merged = pd.concat([old_df, new_df], ignore_index=True)

            # 如果有 uid 列，就按 uid 去重；否则全行去重
            if "uid" in merged.columns:
                merged = merged.drop_duplicates(subset=["uid"])
            else:
                merged = merged.drop_duplicates()
        else:
            merged = new_df

        merged.to_csv(out_csv, index=False)
        print(f"\n All done. Output CSV saved to: {out_csv}")
    else:
        print("\n No new clips generated. Maybe everything was already cut?")


if __name__ == "__main__":
    main()

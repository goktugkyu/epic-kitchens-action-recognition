#!/usr/bin/env python3

import argparse

import csv

import os

from pathlib import Path



def load_kept_video_ids(kept_file):

    """

    kept_file: one mp4 id per line, e.g.

      P01_01_a0001.MP4

      P01_01_a0002.MP4

    We strip the extension to match CSV video_id, e.g. P01_01_a0001

    """

    kept = set()

    with open(kept_file, "r") as f:

        for line in f:

            line = line.strip()

            if not line:

                continue

            fname = os.path.basename(line)

            stem, _ = os.path.splitext(fname)  # P01_01_a0001.MP4 -> P01_01_a0001

            kept.add(stem)

    print(f"[INFO] Loaded {len(kept)} kept video_ids (stem) from {kept_file}")

    return kept



def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--csv_in", required=True, help="Original train_clips_all.csv")

    parser.add_argument("--csv_out", required=True, help="Filtered csv output")

    parser.add_argument("--kept_ids", required=True, help="Text file with kept mp4 ids (one per line)")

    parser.add_argument(

        "--videoid_col",

        type=int,

        default=2,   # C 列 = index 2

        help="0-based index of CSV column that contains video_id",

    )

    args = parser.parse_args()



    kept_video_ids = load_kept_video_ids(args.kept_ids)



    csv_in = Path(args.csv_in)

    csv_out = Path(args.csv_out)



    kept_rows = 0

    dropped_rows = 0



    with csv_in.open("r", newline="") as fin, csv_out.open("w", newline="") as fout:

        reader = csv.reader(fin)

        writer = csv.writer(fout)



        # 复制 header

        header = next(reader, None)

        if header is not None:

            writer.writerow(header)



        for row in reader:

            if not row:

                continue

            try:

                video_id = row[args.videoid_col].strip()

            except IndexError:

                print(f"[WARN] row has no column {args.videoid_col}: {row}")

                dropped_rows += 1

                continue



            if video_id in kept_video_ids:

                writer.writerow(row)

                kept_rows += 1

            else:

                dropped_rows += 1



    print(f"[DONE] kept_rows={kept_rows}, dropped_rows={dropped_rows}")

    print(f"[INFO] Filtered CSV written to: {csv_out}")



if __name__ == "__main__":

    main()




#!/usr/bin/env python3

import argparse

import subprocess

import json

from pathlib import Path

import os



def get_duration(video_path):

    """Return duration in seconds using ffprobe, or None if failed."""

    try:

        cmd = [

            "ffprobe",

            "-v", "error",

            "-show_entries", "format=duration",

            "-of", "json",

            str(video_path),

        ]

        out = subprocess.check_output(cmd)

        data = json.loads(out)

        return float(data["format"]["duration"])

    except Exception as e:

        print(f"[WARN] ffprobe failed on {video_path}: {e}")

        return None



def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input_dir", required=True, help="Dir with original slices")

    parser.add_argument("--output_dir", required=True, help="Dir to store filtered slices")

    parser.add_argument("--min_duration", type=float, default=1.0,

                        help="Minimum duration in seconds to keep")

    parser.add_argument("--exts", nargs="+", default=[".mp4", ".MP4", ".mkv", ".avi"])

    parser.add_argument("--copy", action="store_true",

                        help="Copy files instead of symlink")

    args = parser.parse_args()



    in_dir = Path(args.input_dir).resolve()

    out_dir = Path(args.output_dir).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)



    kept_log = open(out_dir / "kept_slices.txt", "w")

    drop_log = open(out_dir / "dropped_slices.txt", "w")



    print(f"[INFO] Scanning {in_dir} ...")

    videos = [p for p in in_dir.rglob("*") if p.suffix in args.exts]

    print(f"[INFO] Found {len(videos)} video slices")



    kept = 0

    dropped = 0



    for vid in videos:

        dur = get_duration(vid)

        if dur is None:

            print(f"[WARN] Cannot get duration for {vid}, dropping.")

            drop_log.write(f"{vid}\tNO_DURATION\n")

            dropped += 1

            continue



        if dur < args.min_duration:

            print(f"[DROP] {vid} duration={dur:.3f}s")

            drop_log.write(f"{vid}\t{dur:.3f}\n")

            dropped += 1

            continue



        # Keep: create a symlink (or copy) under output_dir using the same relative path


        rel = vid.relative_to(in_dir)

        target = out_dir / rel

        target.parent.mkdir(parents=True, exist_ok=True)



        if target.exists():

            kept_log.write(f"{vid}\t{dur:.3f}\n")

            kept += 1

            continue



        if args.copy:

            import shutil

            shutil.copy2(vid, target)

        else:

            os.symlink(vid, target)



        print(f"[KEEP] {vid} -> {target}  duration={dur:.3f}s")

        kept_log.write(f"{vid}\t{dur:.3f}\n")

        kept += 1



    kept_log.close()

    drop_log.close()

    print(f"[DONE] kept={kept}, dropped={dropped}")

    print(f"[INFO] Logs in: {out_dir / 'kept_slices.txt'} and {out_dir / 'dropped_slices.txt'}")



if __name__ == "__main__":

    main()



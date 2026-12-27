"""The animated banner of the README: the robot's half of several case videos in a grid.

    python tools/banner.py banner.webp <case>=<preview.mp4>[@start second] ... [--columns 4 --seconds 6]
"""

import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--width", type=int, default=240)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--quality", type=int, default=55)
    args = parser.parse_args()
    inputs, filters = [], []
    height = args.width * 13 // 16 // 2 * 2
    for i, item in enumerate(args.videos):
        path, _, start = item.partition("=")[2].partition("@")
        inputs += ["-ss", start or "0", "-t", str(args.seconds), "-i", path]
        # the right half of the picture, without the caption
        filters.append(f"[{i}]crop=iw/2:ih-40:iw/2:40,crop=iw:iw*13/16,scale={args.width}:{height}:flags=lanczos,fps={args.fps},"
                       f"tpad=stop_mode=clone:stop_duration={args.seconds},trim=duration={args.seconds},setpts=PTS-STARTPTS[v{i}]")
    layout = "|".join(f"{i % args.columns * args.width}_{i // args.columns * height}" for i in range(len(args.videos)))
    chain = ";".join(filters) + ";" + "".join(f"[v{i}]" for i in range(len(args.videos)))
    chain += f"xstack=inputs={len(args.videos)}:layout={layout}:fill=white[out]"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *inputs, "-filter_complex", chain, "-map", "[out]", "-c:v",
                    "libwebp_anim", "-q:v", str(args.quality), "-compression_level", "5", "-loop", "0", args.output], check=True)


if __name__ == "__main__":
    main()

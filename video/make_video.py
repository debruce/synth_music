"""Render the Outside the Zoo machine video and mux in the song.

    uv run video/make_video.py [--res 1920x1080] [--samples 24] [--jobs 2]
    uv run video/make_video.py --preview 20,85,150     # a few stills

Frames go to out/video_frames/ and are resumable: rerunning skips frames
already rendered. The result is out/outside_the_zoo.mp4.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
EVENTS = OUT / "outside_the_zoo_events.json"
FRAMES = OUT / "video_frames"
FPS = 30


def blender(*args) -> subprocess.Popen:
    cmd = ["blender", "-b", "-P", str(ROOT / "video/machines.py"), "--", str(EVENTS), *args]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res", default="1920x1080")
    p.add_argument("--samples", default="24")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--preview")
    a = p.parse_args()
    if not EVENTS.exists():
        sys.exit("render the song first: uv run songs/outside_the_zoo.py")
    if a.preview:
        blender(str(OUT / "video_stills"), "--still", a.preview, "--res", a.res,
                "--samples", a.samples).wait()
        return

    n = int(json.loads(EVENTS.read_text())["duration"] * FPS) + 1
    # interleaved chunks so every job works across the whole song
    chunk = 300
    ranges = [(s, min(s + chunk - 1, n)) for s in range(1, n + 1, chunk)]
    FRAMES.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(ranges), a.jobs):
        procs = [blender(str(FRAMES), "--start", str(s), "--end", str(e), "--res", a.res,
                         "--samples", a.samples) for s, e in ranges[i:i + a.jobs]]
        for pr in procs:
            pr.wait()
        done = len(list(FRAMES.glob("f_*.png")))
        print(f"{done}/{n} frames", flush=True)

    mp4 = OUT / "outside_the_zoo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", str(FRAMES / "f_%04d.png"), "-i", str(OUT / "outside_the_zoo.wav"),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart",
                    str(mp4)], check=True)
    print("->", mp4)


if __name__ == "__main__":
    main()

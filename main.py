"""make.fun entrypoint (stdlib only): hand in the sheet of stills.

The graded program: copies keyframes.jpg (the 8-still sheet of video.mp4,
made with the exact ffmpeg commands in RULES.txt) to /output/entry.png
and prints that path.
"""
import os
import shutil

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
shutil.copyfile(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "keyframes.jpg"),
    out,
)
print(out)

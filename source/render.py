import sys, subprocess, argparse
from multiprocessing import Pool
import cairo
import numpy as np
import scenes
from lib import W, H

FPS = 60
ARGS = None


def frame(i):
    T = i / FPS
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(s)
    scenes.render(c, T, ARGS.install)
    s.flush()
    a = np.ndarray((H, W, 4), np.uint8, s.get_data())
    return a[:, :, :3].tobytes()  # BGR + pad -> take BGR


def init(args):
    global ARGS
    ARGS = args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", type=float, nargs="*")
    ap.add_argument("--out", default="out.mp4")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=scenes.DURATION)
    ap.add_argument("--install", default=scenes.INSTALL)
    ap.add_argument("--audio")
    args = ap.parse_args()
    global ARGS
    ARGS = args
    if args.still:
        for T in args.still:
            s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
            scenes.render(cairo.Context(s), T, args.install)
            s.write_to_png(f"still_{T:05.2f}.png")
        return
    n0, n1 = int(args.start * FPS), int(args.end * FPS)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if args.audio:
        cmd += ["-ss", str(args.start), "-i", args.audio, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", args.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(args,)) as pool:
        for k, buf in enumerate(pool.imap(frame, range(n0, n1), chunksize=4)):
            ff.stdin.write(buf)
            if k % 300 == 0:
                print(f"frame {n0 + k}/{n1}", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()

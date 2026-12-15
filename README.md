# flashfold media

Launch video and preview for [flashfold](https://github.com/harish-nair-ai/flashfold). Kept on this branch so installing flashfold from GitHub never downloads them.

| File | What it is |
|---|---|
| `flashfold-launch.mp4` | the launch video, 59 s, 1920x1080, 60 fps, with sound |
| `preview.webp` | a silent 15 s loop used at the top of the README |
| `poster.jpg` | the end card, as a still |
| `source/` | the scripts that draw every frame and synthesize the score |

Everything is drawn in code (pycairo, numpy, scipy, ffmpeg). Fonts: Inter and JetBrains Mono.

```bash
pip install pycairo numpy pillow scipy
cd source
python audio.py                                   # writes score.wav
python render.py --audio score.wav --out flashfold-launch.mp4
python render.py --install "pip install flashfold" --audio score.wav --out launch-pypi.mp4
```

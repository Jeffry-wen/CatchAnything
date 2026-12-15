# CatchAnything

Project website for **CatchAnything: Fast Tracking Meets Sparse Memory-Guided MLLM Grounding for Vision-Language Tracking**.

The `gh-pages` branch contains the project website. The [main branch](https://github.com/Jeffry-wen/CatchAnything/tree/main) contains the inference code and setup instructions.

## Preview locally

```bash
git clone --single-branch --branch gh-pages git@github.com:Jeffry-wen/CatchAnything.git
cd CatchAnything
python3 scripts/build.py
python3 -m http.server 8080 --directory dist
```

Open http://localhost:8080. Use an HTTP server rather than opening index.html directly, because the gallery loads JSON catalogues.

## GitHub Pages

Deployment is disabled while the repository is private. To publish after the repository becomes public, select **GitHub Actions** under **Settings → Pages → Build and deployment**. Allow the `gh-pages` branch in the `github-pages` deployment environment. Push a commit to `gh-pages` to deploy the static site at https://jeffry-wen.github.io/CatchAnything/. Changes on `main` do not deploy the website.

The site is static and has no runtime framework, CDN or external-font dependency. All links are relative and support the repository subpath.

## Editing

- `index.html`: title, sections, paper links and text.
- `site-data.js`: authors, affiliations, benchmark and efficiency tables.
- `assets/data/videos.json` and `assets/data/featured.json`: video descriptions and selection.
- `styles.css` and `app.js`: layout and interactive controls.
- `assets/favicon.svg`: blue tracking-frame icon; PNG, ICO and mobile variants are included.
- `scripts/build.py`: constructs the public deployment artifact.

## Paper release and results

The manuscript PDF is not included in the current repository tree or the Pages deployment. Both paper entries link directly to the [arXiv PDF](https://arxiv.org/pdf/2612.09833).

Benchmark accuracy, efficiency and ablation values follow the supplied manuscript tables. Individual video AUC, IoU and timing measurements are separately labeled demonstrations, not replacements for the paper’s dataset-level results.

## Results and media

The gallery includes 48 tracking examples. Opening examples show the mean IoU for the displayed clip. Open a clip for its full-sequence AUC where available. The paper’s LaSOT measurements supply the overall FPS and latency results.

## Speed replay

The speed comparison uses the first 360 frames of three LaSOT sequences (boat-4, bird-17 and gorilla-6). Each clip compares playback at a reference rate of 30 FPS with independent recordings of the single RTX 5090 and dual RTX 5090 TensorRT systems. Both runs use identical frames and language. Measured times include initialization through output 360 and exclude preparation, model loading, warm-up and the final wait at the end of the full sequence. Replay settings also differ between deployments.

A separate 300-frame juggling clip compares 25 FPS playback with the original single-GPU recording. Its 4.24 s measurement includes the final wait.

Each replay uses one video stream containing the synchronized views. The player in `assets/timing-replay.js` displays them on one clock. The file `assets/data/timing-replays.json` stores cumulative completion times in microseconds for each frame, together with excerpt mean IoU and full-sequence AUC when available. The browser replays recorded predictions.

Public-video sources, credits and licenses are available in the gallery dialogs and the juggling replay details. Paper figures, benchmark imagery and third-party clips retain their respective rights and licenses.

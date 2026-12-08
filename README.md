# CatchAnything

Project website for **CatchAnything: Fast Tracking Meets Sparse Memory-Guided MLLM Grounding for Vision-Language Tracking**.

This repository contains the project website. Research code, data preparation instructions and model releases are being organized and are marked **Coming soon** on the page.

## Preview locally

```bash
git clone git@github.com:Jeffry-wen/CatchAnything.git
cd CatchAnything
python3 scripts/build.py
python3 -m http.server 8080 --directory dist
```

Open http://localhost:8080. Use an HTTP server rather than opening index.html directly, because the gallery loads JSON catalogues.

## GitHub Pages

In **Settings → Pages → Build and deployment**, select **GitHub Actions**. The included workflow publishes on pushes to main. The expected site address is https://jeffry-wen.github.io/CatchAnything/.

The site is static and has no runtime framework, CDN or external-font dependency. All links are relative and support the repository subpath.

## Editing

- `index.html`: title, sections, paper placeholders and text.
- `site-data.js`: authors, affiliations, benchmark and efficiency tables.
- `assets/data/videos.json` and `assets/data/featured.json`: video descriptions and selection.
- `styles.css` and `app.js`: layout and interactive controls.
- `assets/favicon.svg`: blue tracking-frame icon; PNG, ICO and mobile variants are included.
- `scripts/build.py`: constructs the public deployment artifact.

## Paper release and results

The manuscript PDF is not included in the current repository tree or the Pages deployment. Both paper entries remain nonclickable **Coming soon** placeholders until the arXiv link is available.

Benchmark accuracy, efficiency and ablation values follow the supplied manuscript tables. Individual video AUC, IoU and timing measurements are separately labeled demonstrations, not replacements for the paper’s dataset-level results.

## Results and media

The gallery contains 37 curated tracking clips and a separate measured-timing replay. Opening examples display **whole-sequence AUC**; other qualitative examples display **mean IoU** where indicated. Curated examples are not dataset averages. Predictions were produced by saved evaluations, not by inference in the browser. Browser playback cadence is not model FPS.

The timing replay follows recorded per-frame completion times, includes initialization and final waiting, and excludes weight loading, compilation and rendering. Reported headline FPS and latency come from the paper's LaSOT measurements, with hardware and GPU count explicitly labeled.

Public-video sources, credits and licenses are available in the gallery dialogs and credits panel. Paper figures, benchmark imagery and third-party clips retain their respective rights and licenses.

## Accelerated timing showcase

The introductory timing replay is followed by three dual-GPU TensorRT examples from LaSOT: boat-4, bird-17 and gorilla-6. Each displays the first 360 predictions from its own recorded run. Right-hand frame selection uses cumulative measured frame times; the left is explicitly a 30 FPS viewing reference, not an assertion about original capture cadence. The three traces are independent, not simultaneous multi-stream throughput. Time to frame 360 includes initialization and excludes the full-sequence final wait. Full-sequence AUC and excerpt mean IoU are labeled separately in `assets/data/accelerated.json`. The original single-GPU public-video replay remains unchanged; these different scenes are not a controlled same-input speed comparison.

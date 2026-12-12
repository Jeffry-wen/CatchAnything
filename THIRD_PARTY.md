# Third-party code and model terms

The project code retains its MIT license. Third-party code and pretrained weights retain their original terms and attribution.

- The Local Tracker runtime integrates [LoRAT](https://github.com/LitingLin/LoRAT), pinned to `5260744ff0a65207a73289bbda1788c377d23bcc`, with project-trained merged weights and the CatchAnything cooperation/memory pipeline. The external source is installed separately. Apache-2.0 notice: `third_party/LoRAT_LICENSE`.
- The DINOv2 backbone and weights retain their upstream terms.
- Eagle / LocateAnything runtime components are vendored under `third_party/Embodied`. Source: https://github.com/NVlabs/Eagle . Retained notices: `third_party/Eagle_LICENSE`, `third_party/Eagle_LICENSE_MODEL`. Existing source headers remain intact.
- The Semantic Grounder bundle includes derived model weights; its original model license is shipped with the bundle. The MIT code license does not relicense those weights.
- Dataset media/annotations are obtained separately and remain governed by their respective original terms.

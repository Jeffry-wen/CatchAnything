# Inference protocol

| Parameter | CatchAnything | CatchAnything-Accelerate |
|---|---|---|
| GPUs per sequence | 1 | 2 (Local Tracker / Semantic Grounder) |
| Native Local Tracker | torch.compile + CUDA Graph | TensorRT + CUDA Graph |
| Grounder | BF16 native, SDPA, merged LoRA | BF16 with TensorRT LM prefill, native vision/cached decode |
| Memory visual-feature cache | 64 MiB | disabled |
| Startup observations | no-memory localization at offsets 0, 5, 10 after first valid localization | same target offsets, asynchronously requested |
| Startup waits | synchronous at target frames | nonblocking after initial localization; busy requests delay confirmation |
| M1 selection | language box from observation with largest language/continuous-head IoU | same |
| Grounding period | ceil(k × 0.1 × original sequence length), excluding EOF | same |
| Requests in flight | at most one | at most one |
| History | 512 original-resolution RGB frames on CPU, upload when replayed | 96 original-resolution frames on GPU |
| Ordinary replay | at most 10 uniformly sampled forward steps | at most 2 |
| Takeover | valid candidate AND current main confidence < 0.6 | valid candidate AND current main confidence < 0.75 |
| Mean confidence gate | disabled | disabled |
| Stable-overlap deferral | disabled | disabled |
| Short-term slots after takeover | retain three, then roll normally | same |

The dual-GPU threshold of 0.75 preserves the configuration associated with the paper's 63.60 LaSOT AUC. The historical 0.6 dual-GPU speed run is a separate setting; use `--instant-threshold 0.6` explicitly to reproduce that setting. Never label it as the same accuracy run.

## Causal coordination

The initial valid language localization initializes the Local Tracker. Startup confirmation uses no memory, and updates the **long-term anchor M1**, not a short-term slot. Selected historical initialization is propagated to the current frame before application. If initial localization is invalid, the next frame is tried.

During normal tracking, the Grounder receives the source RGB image, the fixed target description and the selected six-slot memory. A returned valid historical box initializes an independent candidate. Cached frames are uniformly sampled up to the maximum number of replay steps, including the current output frame. Replay executes synchronously at a main-loop boundary: the main tracker does not advance during that catch-up operation. Therefore the candidate and main predictions compared for takeover refer to the same frame. This is asynchronous grounding, not a third independently advancing replay thread.

If the required historical frame has fallen out of the cache, replay is rejected and the main tracker remains active. When a periodic deadline arrives while the Grounder is busy, the request waits until it can be submitted; missed deadlines are not all replayed as a queue of stale requests. Invalid ordinary results schedule a retry five frames later, up to three retries. Events record actual source/delivery frames and rejection reasons.

## Local Tracker

ViT-L/14, template 196×196, search 378×378, 27×27 response grid, template crop factor 2.0, search factor 5.0, Hann penalty 0.45 and minimum object size 10 pixels. The merged local checkpoint has no inference-time language bridge. Classification supplies confidence; box regression supplies normalized candidate geometry. The postprocessor selects a penalized peak and maps the prediction back to image pixels.

## Memory and decoding

Six memory slots, eight memory tokens per slot: one anchor, two additional long-term representatives and three short-term FIFO observations. Admission requires three consecutive confidence scores ≥0.8, at least ten frames since insertion, and valid geometry/features. Long-term coverage uses a bounded reference buffer of 12 and a gain margin of 0.01. These are not the replay-image cache or the takeover threshold.

The language decoder first parses the first MTP box. Invalid/unparseable MTP falls back to autoregressive decoding from the original input; native `none` semantics are retained. The continuous head is recorded separately. Ordinary refresh is language-first; startup compares language and continuous boxes to select M1. The frozen checkpoint's processor, score normalization, memory bias and prompt contract are loaded from its bundle.

RGB JPEG uses CUDA decoding; other formats use the reader fallback. The single-GPU history is copied to CPU at original resolution and uploaded only when needed. There is no added full-image resolution cap. Large images can exceed available VRAM/RAM; changing caps or cache length changes the tested configuration.

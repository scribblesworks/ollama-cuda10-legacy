# CUDA 10.2 qualification

At the time of qualification, the default image used the CUDA matrix bridge. The qualified native image used the Kepler ggml backend. The test host had a GTX 760 (sm_30), 1,998 MiB of GPU memory, driver 470.256.02 and CUDA 10.2.89. Tests used Ollama d63b702609c4300a2ca07be2bdb0adb9834725e5 and llama.cpp 6c01da6278ab6c69ed67d9124806b50d2b299ba7. The no-cache native image ID was sha256:2ebbdff91a6e3fce90462d115d3e65a3e0458664582386350853a5c629b44dad. All 36 build inputs matched inputs.sha256.

## Independent numerical contracts

Relative L2 divides the Euclidean length of the full-vocabulary error by the square root of the larger of the reference squared norm and 1e-12. Each logit contributes, including near-zero values. The probes also report maximum absolute error and absolute error for reference magnitudes at or below 1e-5. Limits apply to each tested vector.

| Profile | Gate | Worst measured error |
| --- | --- | --- |
| Expanded-weight CPU reference versus native CUDA | Relative L2 ≤ 0.5% and absolute logit error ≤ 0.1 | 0.45610% and 0.055275 |
| Original packed CPU versus CUDA packed compatibility profile | Relative L2 ≤ 2.5% | 2.44737% on a 31-token prefix. Across 512 context-fill positions the worst was 0.21020%. |
| Qwen3.5 packed CPU versus CUDA at recurrent checkpoints | Relative L2 ≤ 2.5% | 0.44215% on restored replay. All five leading token IDs matched in order at prefix, decode and replay. |
| CPU FP32 decode, same-backend shift and restore | Relative L2 ≤ 0.5% | 0.38107%, 72/72 passed |
| Native CUDA FP32 decode, same-backend shift and restore | Relative L2 ≤ 0.5% | 0.43120%, 72/72 passed |

The original packed CPU failed its earlier strict shift trial at 1.2295%. Across the expanded shift grid, both original packed modes failed all 72 comparisons. Worst errors were 5.16284% on CPU and 4.35408% on CUDA. An earlier CUDA build also failed the separate packed compatibility gate at 3.01%. These results remain failures for those builds and modes. The README gives the separate FP32 decode settings. Both sides of a shift comparison use identical arithmetic.

Seven warm trials of 32 serial teacher-forced tokens each gave median latency of 2.42 ms/token for original CPU and 14.68 for CPU FP32 decode. Native CUDA took 7.45 and 8.52 ms/token respectively. The cost measurements excluded loading and disabled scheduler traces.

## Model and placement coverage

The runner passed GLM-OCR image generation, Qwen3.5 image and structured-text requests, SmolVLM CPU/CUDA raw-output parity, and Qwen2.5 text generation. SmolVLM on both backends added whitespace relative to two human references. In the Qwen3.5 review, CUDA completed 220 recurrent convolutions, 220 gated delta operations and 968 unary operations. Other supported instances ran on CPU. These results cover the model files and shapes tested. They do not establish universal compatibility.

At context 4096 the native GLM-OCR comparison used 17/18 text layers and 264 projector weight tensors on CUDA. Another 84 projector tensors remained on CPU. Full measured vision and text weights plus KV required 1,767.25 MiB before workspaces. The 256 MiB reserve left at most 1,742 MiB. Device attention, indexed KV updates, recurrent state and supported adjacent operations can use device-owned buffers. The CPU retains host orchestration, tokenization and image-file decode. The build has no CUDA implementation for external subtitle rasterization or padding. Native RGB resampling and normalization are selectable. Greedy sampling ran on CUDA. Grammar and reasoning-budget policies retain upstream host sampling. Stochastic equivalence and arbitrary multimodal coordinate shifts have not been qualified. The pinned memory API disables shifts for multiple position coordinates.

All 24 warm OCR responses across CPU, bridge and native arms matched the saved raw reference, including musical notes. Four 960–1152 pixel square capture types had two repetitions per arm. Median total times ranged from 175.21–273.84 seconds on CPU, 93.99–179.51 on the bridge and 59.54–95.58 on native. Sampled peaks were 0, 659 and 1,709 MiB respectively. The matched runs used a two-CPU quota and the same prompt and request bytes for each cue. Timings on the shared host are specific to this workload.

The device suite tested grouped heads, strided views, attention masks, allocation refusal and retry, sequence isolation, context limits and 256 cache cycles. After a cancelled HTTP request the native runner completed 80 exact alternating OCR responses. Across the last 60, tracked GPU buffers stayed at 1,718,379,780 bytes. This is a bounded stability result. Long-duration mixed-model serving remains unqualified.

The source export includes no models, prompts, media captures, credentials or host deployment configuration. The two upstream licenses accompany the source. Third-party notices are in the native image. Licensing of the project's own source remains undecided.

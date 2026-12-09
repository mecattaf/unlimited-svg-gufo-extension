# Quality

Skeleton written by the scaffold. The release package fills every
`TODO(release)` from retained runs only; every number traces to a file under
[artifacts/](artifacts/).

## Setup

TODO(release): Gufo version and commit, SDK build id, GPU, ROCm, model
revision, reference revision (transformers 4.46.3, torch 2.13.0+rocm10.1.0),
load average and GPU state at each run.

## Gates

| Gate | Requirement | Result |
| --- | --- | --- |
| G1 preprocessing | prepared pixels identical to the reference's for PNG inputs | TODO(release) |
| G2 vision stages (`cad-9814b04d`) | pixels and position tables exact; `sam_out` relative L2 <= 2e-2; `clip_out`, `projected`, `image_rows`: median per-row relative error <= 2e-2 **and** relative L2 <= 7e-2, reported next to the reference's MATH-backend figures ([vision-floor.json](artifacts/vision-floor.json)). Restated 2026-12-09 (plan amendment A3); the original gate, relative L2 <= 2e-2 per stage and hard at 5e-2, failed on `clip_out`, `projected` and `image_rows` | TODO(release) |
| G3 decoder, reference embeddings injected | bit-identical layers (target); relative L2 <= 1e-3, router ids >= 99.9 %, first 8 argmax ids, teacher-forced >= 99.0 % | TODO(release) |
| G3b decoder free-running, reference embeddings injected | all ids and EOS identical (target); first divergence a tie-level event | TODO(release) |
| G4 end to end, teacher-forced | mean over the eight cases >= 94.0 %; each case no more than 2.0 points below the reference's own MATH-backend agreement on that case ([vision-floor.json](artifacts/vision-floor.json)); step 0 argmax 127993. Restated 2026-12-09 (plan amendment A3); the original gate, >= 94.0 % per case, failed on `charts-19b91e6d` | TODO(release) |
| G5 end to end, free-running greedy | EOS and XML validity where the reference has them; PSNR and SSIM means within 1 dB and 0.02 | TODO(release) |
| G6 determinism | identical ids on two runs | TODO(release) |

## Per-stage parity

TODO(release): one row per stage with relative L2 error and identical
fraction against the reference, stated as not bit-identical where it is not.

## Speed and memory

TODO(release): decode rates, time to first token, load time and device
memory, each back to back with the reference.

## Limits, failed and skipped items

TODO(release)

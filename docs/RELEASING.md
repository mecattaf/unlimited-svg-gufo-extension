# Releasing

A release is proposed only after the exact source revision and the installed
module pass the hard gates in [QUALITY.md](QUALITY.md) (G1 to G6). Publish
measured limits with the results. Every number in README, QUALITY, the
release notes and the registry pull request traces to a file under
[artifacts/](artifacts/).

GitHub writes for this repository use the authenticated `gh` CLI as
`mecattaf`. Before every write, run `gh api user --jq .login` and require that
exact login; verify the resulting author after writing. A connected app or
another account is not a fallback.

## Checklist

1. **Evidence.** Write `docs/QUALITY.md` and the JSON artifacts from the
   retained runs only. Fill README: `grep -c 'TODO(release)' README.md` is 0.
   Add the "Known to build" row (Gufo version, commit, API, date). Scrub host
   paths, host names and personal names from the artifacts. No bench image
   and no SVG generated from a bench image is committed; the example under
   `docs/example/` is the SVG generated for `tests/fixtures/sample-diagram.png`.
2. **Source checks.** `tools/dev/check.sh lint`; Gufo's
   `tools/models/lock.py --check` on the repository; `extension.json` is
   valid JSON; new and changed C++ follow `.clang-format`; every included Gufo
   header is public or listed in README "Gufo compatibility"; every linked
   library is declared or listed in README "Build requirements". No weights,
   compiled artifacts, credentials or unrelated files in the tree. Runtime
   inference makes no network calls and starts no processes.
3. **Commit and push `main`.** Install by Git URL at that exact commit with
   `gufo extension install <repository>@<commit>`, offline, in fresh
   directories, and run the smoke request; record
   `docs/artifacts/install-verification-<version>.json` (commit tested, module
   SHA-256, Gufo version, date; 0.1.0's is `install-verification.json`). That adds a commit, so repeat the install on the final
   commit and record the result in the release notes rather than in the tree.
   Compute the tree digest from a clean clone with the registry's
   `tools/registry.py digest`.
4. **Benchmarks.** The registry requires them for every release. Commit
   everything else first: after the measured commit only
   `docs/benchmarks.json`, `docs/artifacts/bench.json`,
   `docs/artifacts/charts/` and Markdown files may change. Install that
   commit, then from a clean Gufo checkout at the tested release run
   `tools/image_bench.py` and add its output with `model-bench.py record`,
   and run the `loading` table, both with `--bench-dir <this repository>/docs`
   and `--extension unlimited_svg=<version>@<full commit>`. Check with the
   registry's `tools/registry.py benchmarks docs/benchmarks.json
   unlimited_svg <version>`.
5. **Tag and release.** `git tag -a vX.Y.Z -m "unlimited_svg X.Y.Z"`,
   `git push origin vX.Y.Z`,
   `gh release create vX.Y.Z --title "unlimited_svg X.Y.Z" --notes-file <notes>`.
   The notes say what it is, the tested Gufo, the model revision, the parity
   summary with the hard numbers, speed, limits, and the install command with
   the full commit hash. Verify the tag and release author.
6. **Registry entry.** In the fork of `gufo-org/gufo-extension`, on a branch
   synced with upstream `main`, write `extensions/unlimited_svg.json`: name
   `unlimited_svg`, the public repository URL, license expression
   `MIT AND BSD-3-Clause`, maintainer `@mecattaf`, version equal to
   `extension.json`, the full commit hash, the exact tree digest, API floor
   `>= 0.3.76`, platform `linux` only, and concise notes grounded in the
   retained evidence. Run `tools/registry.py index`, `check` and
   `verify unlimited_svg`; all three must pass.
7. **Self-review, one pass**, against the registry's `REVIEW.md` and its
   review skill, with file and line evidence for each item. A finding that
   needs a source change means `0.1.1` (new commit, new tag, new digest),
   never a moved tag.
8. **Pull request.** Rebase on upstream `main`, regenerate `index.json`, push
   to the fork and open one pull request touching exactly
   `extensions/unlimited_svg.json` and `index.json`. Verify the author. A
   registry pull request is a submission, not a listing.

Never edit a merged release in place. A fix gets a new source commit, a new
version and a new reviewed release. Recompute the digest after the final
source change; local untracked files alter the tree digest too.

## The reference floor of gates G2 and G4

G2 and G4 are stated against the reference's own spread when only its vision
attention kernel changes (AOTriton, PyTorch's default here, against
PyTorch's MATH backend). [artifacts/vision-floor.json](artifacts/vision-floor.json)
holds those figures and names the run behind each. These commands reproduce
them. Run each with the reference interpreter (torch 2.13.0+rocm10.1.0,
transformers 4.46.3) through `tools/dev/gpu_step.sh LABEL --`, on the
qualification GPU. `$MODEL` is the model snapshot at the pinned revision,
`$BENCH/reference/<id>` a reference run (`token_ids.json`, `tensors/`), and
`$EXT` a `reference_run.py --capture-extended` run of
`cad-9814b04d`'s `prepared.png` (test T5).

```sh
# G4 floor: the reference teacher-forced against its own ids, vision SDPA on MATH (one case each)
$REFPY tools/reference/reference_teacher_forced.py --variant math \
    --reference-ids $BENCH/reference/<id>/token_ids.json -- \
    --snapshot $MODEL --image $BENCH/inputs/<id>.<ext> --out <dir>
# the same, free-running, then scored like G5 (charts-19e595f4)
$REFPY tools/reference/reference_teacher_forced.py --variant math --free \
    --reference-ids $BENCH/reference/<id>/token_ids.json -- --snapshot $MODEL --image <input> --out <dir>
$REFPY tools/score_svg.py --ref $BENCH/reference/<id> --ids <dir>/token_ids.json --out <dir>/score.json
# G2 floor: the reference's tower with MATH attention, against its own capture
$REFPY tools/reference/reference_math_tower.py --snapshot $MODEL --tensors $EXT/tensors --out <file>
# per-layer replay from the captured inputs (attention arithmetic only)
$REFPY tools/reference/reference_vision_replay.py --snapshot $MODEL --tensors $EXT/tensors --out <file>
```

`--variant none` is the control (it must agree at every position) and
`--variant ours` emulates this extension's attention arithmetic inside the
reference. The gates are then checked against the floor:

```sh
python3 tools/compare_stages.py --mode vision --ours <probe run>/stages \
    --reference $BENCH/reference/cad-9814b04d/tensors --reference $EXT/tensors \
    --floor docs/artifacts/vision-floor.json --out <file>
python3 tools/token_parity.py --runs <T8 runs> --reference $BENCH/reference \
    --floor docs/artifacts/vision-floor.json --decoder-only cad-9814b04d=<T7 run> --out <file>
```

`compare_stages.py` needs numpy (the reference interpreter has it);
`token_parity.py` needs only Python. The committed
[stage-parity-vision.json](artifacts/stage-parity-vision.json) and
[token-parity.json](artifacts/token-parity.json) are their outputs on the
retained runs.

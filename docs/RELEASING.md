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
   `docs/artifacts/install-verification.json` (commit tested, module SHA-256,
   Gufo version, date). That adds a commit, so repeat the install on the final
   commit and record the result in the release notes rather than in the tree.
   Compute the tree digest from a clean clone with the registry's
   `tools/registry.py digest`.
4. **Tag and release.** `git tag -a v0.1.0 -m "unlimited_svg 0.1.0"`,
   `git push origin v0.1.0`,
   `gh release create v0.1.0 --title "unlimited_svg 0.1.0" --notes-file <notes>`.
   The notes say what it is, the tested Gufo, the model revision, the parity
   summary with the hard numbers, speed, limits, and the install command with
   the full commit hash. Verify the tag and release author.
5. **Registry entry.** In the fork of `gufo-org/gufo-extension`, on a branch
   synced with upstream `main`, write `extensions/unlimited_svg.json`: name
   `unlimited_svg`, the public repository URL, license expression
   `Apache-2.0 AND BSD-3-Clause`, maintainer `@mecattaf`, version equal to
   `extension.json`, the full commit hash, the exact tree digest, API floor
   `>= 0.3.76`, platform `linux` only, and concise notes grounded in the
   retained evidence. Run `tools/registry.py index`, `check` and
   `verify unlimited_svg`; all three must pass.
6. **Self-review, one pass**, against the registry's `REVIEW.md` and its
   review skill, with file and line evidence for each item. A finding that
   needs a source change means `0.1.1` (new commit, new tag, new digest),
   never a moved tag.
7. **Pull request.** Rebase on upstream `main`, regenerate `index.json`, push
   to the fork and open one pull request touching exactly
   `extensions/unlimited_svg.json` and `index.json`. Verify the author. A
   registry pull request is a submission, not a listing.

Never edit a merged release in place. A fix gets a new source commit, a new
version and a new reviewed release. Recompute the digest after the final
source change; local untracked files alter the tree digest too.

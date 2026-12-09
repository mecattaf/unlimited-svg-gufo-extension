#!/bin/sh
# Development checks for this extension (plan section 6, S0).
#
#   check.sh lint              forbidden patterns; POSIX sh and grep only, safe
#                              on any host
#   check.sh configure         configure against the Gufo SDK (compute host
#                              only); nothing is built
#   check.sh syntax FILE...    -fsyntax-only per file with the configured
#                              compile commands (compute host only); never
#                              links, never touches the GPU
#
# Scratch root: $UNLIMITED_SVG_SCRATCH, else the checkout's parent directory
# (its grandparent when the parent is named "wt"). The configure directory is
# <scratch>/build/<checkout name>-configure.
# The SDK defaults to the Gufo v0.41.0 SDK; override with $GUFO_SDK.
set -eu

REPO=$(cd "$(dirname "$0")/../.." && pwd)
NAME=$(basename "$REPO")
PARENT=$(dirname "$REPO")
if [ "$(basename "$PARENT")" = wt ]; then
  DEFAULT_SCRATCH=$(dirname "$PARENT")
else
  DEFAULT_SCRATCH=$PARENT
fi
SCRATCH=${UNLIMITED_SVG_SCRATCH:-$DEFAULT_SCRATCH}
SDK=${GUFO_SDK:-/nix/store/lsmc924m7rcm3cq4n5i2yx6zyqp3mx2y-gufo-0.41.0-sdk/lib/gufo/sdk}
BUILD=$SCRATCH/build/$NAME-configure

usage() {
  echo "usage: check.sh lint | configure | syntax FILE..." >&2
  exit 2
}

# Every file of the checkout that git tracks or would track; without git
# metadata (a staged copy), every regular file outside build output.
list_files() {
  if git -C "$REPO" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$REPO" ls-files --cached --others --exclude-standard
  else
    (cd "$REPO" && find . -type f ! -path './.git/*' ! -path './build/*' \
      ! -path '*/__pycache__/*' | sed 's|^\./||')
  fi | sort -u
}

lint() {
  cd "$REPO"
  failed=0
  report() {
    echo "lint: $1" >&2
    failed=1
  }
  files=$(list_files)
  src_files=$(printf '%s\n' "$files" | grep -E '^(src/|extension\.cmake$)' || true)
  cxx_files=$(printf '%s\n' "$files" | grep -E '\.(cpp|hpp|hip|h)$' || true)

  # Forbidden calls and build constructs under src/ and in extension.cmake.
  for pattern in getenv popen dlopen curl __asm std::thread execute_process \
      FetchContent 'file(DOWNLOAD' ExternalProject add_custom_command \
      'install(CODE' 'install(SCRIPT' try_run pkg_get_variable; do
    for f in $src_files; do
      if grep -n -F -- "$pattern" "$f" >/dev/null; then
        report "$f: forbidden '$pattern': $(grep -n -F -- "$pattern" "$f" | head -1)"
      fi
    done
  done
  for word in 'system' 'fork' 'socket' 'asm'; do
    for f in $src_files; do
      if grep -n -E "(^|[^A-Za-z0-9_])$word *\\(" "$f" >/dev/null; then
        report "$f: forbidden call '$word('"
      fi
    done
  done
  for f in $src_files; do
    if grep -n -E '(^|[^A-Za-z0-9_])exec[lv]' "$f" >/dev/null; then
      report "$f: forbidden exec family call"
    fi
  done

  # Gufo includes: only <gufo/ext/...>; experimental headers only where the
  # plan names them.
  for f in $cxx_files; do
    grep -n -E '^[[:space:]]*#[[:space:]]*include[[:space:]]*[<"]gufo/' "$f" |
      grep -v -E '[<"]gufo/ext/' | while IFS= read -r line; do
        echo "lint: $f: Gufo include outside gufo/ext/: $line" >&2
        echo x
      done | grep -q x && failed=1
    grep -n -F 'gufo/ext/experimental/' "$f" | while IFS= read -r line; do
      case "$f:$line" in
        src/unlimited_svg/session.hpp:*experimental/state_memory.hpp*) ;;
        src/unlimited_svg/runner.cpp:*experimental/admission_query.hpp*) ;;
        *)
          echo "lint: $f: experimental header not allowed here: $line" >&2
          echo x
          ;;
      esac
    done | grep -q x && failed=1
  done

  # Anywhere: remote code, shells, host paths, large files.
  for f in $files; do
    [ -f "$f" ] || continue
    if grep -n -E 'trust_remote_code *= *True' "$f" >/dev/null; then
      report "$f: trust_remote_code enabled"
    fi
    if grep -n -E 'shell *= *True' "$f" >/dev/null; then
      report "$f: subprocess shell enabled"
    fi
    case "$f" in
      docs/artifacts/*) ;;
      *)
        if grep -n -E '(^|[^A-Za-z0-9_.~$}-])/(home|mnt|var/tmp|tmp)/' "$f" >/dev/null; then
          report "$f: host path: $(grep -n -E '(^|[^A-Za-z0-9_.~$}-])/(home|mnt|var/tmp|tmp)/' "$f" | head -1)"
        fi
        ;;
    esac
    case "$f" in
      tests/fixtures/eager_attention_gfx1151.bf16) ;;
      *)
        size=$(wc -c < "$f")
        if [ "$size" -gt 1048576 ]; then
          report "$f: larger than 1 MiB ($size bytes)"
        fi
        ;;
    esac
  done

  if [ "$failed" -ne 0 ]; then
    echo "lint: FAILED" >&2
    exit 1
  fi
  echo "lint: ok ($(printf '%s\n' "$files" | wc -l | tr -d ' ') files)"
}

# Runs the SDK's cmake (configure) or the configured compile commands
# (syntax) with the SDK's environment from sdk.json.
sdk_python() {
  python3 - "$@" <<'PY'
import json
import os
import shlex
import subprocess
import sys

mode, sdk, build, repo = sys.argv[1:5]
files = sys.argv[5:]
with open(os.path.join(sdk, "sdk.json"), encoding="utf-8") as handle:
    meta = json.load(handle)
env = dict(os.environ)
env.update(meta.get("environment", {}))

if mode == "configure":
    argv = [
        meta["cmake"], "-S", sdk, "-B", build, "-G", meta.get("generator", "Ninja"),
        "-C", os.path.join(sdk, "profile.cmake"),
        "-DCMAKE_MAKE_PROGRAM=" + meta["make_program"],
        "-DGUFO_EXTENSION_DIRS=" + repo,
        "-DGUFO_EXTENSION_MODULES=unlimited_svg",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    ]
    print("+ " + shlex.join(argv), flush=True)
    os.execve(argv[0], argv, env)

database = os.path.join(build, "compile_commands.json")
if not os.path.exists(database):
    sys.exit("syntax: no " + database + "; run check.sh configure first")
with open(database, encoding="utf-8") as handle:
    entries = json.load(handle)


def template(suffix):
    for entry in entries:
        command = entry.get("command") or shlex.join(entry["arguments"])
        name = entry["file"]
        if ("gufo_unlimited_svg_hip.dir" in command or
                "gufo_unlimited_svg_hip.dir" in entry.get("output", "")) and \
                name.endswith("src/unlimited_svg/" + suffix):
            return entry["directory"], shlex.split(command), name
    sys.exit("syntax: no gufo_unlimited_svg_hip compile command for " + suffix)


def syntax_argv(argv, source, extra):
    result = []
    skip = False
    for argument in argv:
        if skip:
            skip = False
            continue
        if argument in ("-o", "-MF", "-MT", "-MQ"):
            skip = True
            continue
        if argument in ("-c", "-MD", "-MMD") or argument == source:
            continue
        result.append(argument)
    return result + extra + ["-fsyntax-only"]


cpp = template("provider.cpp")
hip = template("native_ops.hip")
failed = []
for name in files:
    path = os.path.abspath(name if os.path.isabs(name) else os.path.join(repo, name))
    relative = os.path.relpath(path, repo)
    directory, argv, source = hip if path.endswith(".hip") else cpp
    extra = []
    if relative.startswith(("tests/", "tools/")):
        extra += ["-I", os.path.join(repo, "src")]
    stdin = None
    if path.endswith((".hpp", ".h")):
        # A header is checked as the only include of an empty unit.
        extra += ["-x", "c++", "-"]
        stdin = '#include "' + path + '"\n'
    else:
        extra += [path]
    command = ["nice", "-n", "19"] + syntax_argv(argv, source, extra)
    done = subprocess.run(command, cwd=directory, env=env, input=stdin,
                          text=True, capture_output=True)
    if done.returncode == 0:
        print("syntax: ok " + relative + (" (warnings)" if done.stderr.strip() else ""),
              flush=True)
        if done.stderr.strip():
            print(done.stderr, end="", file=sys.stderr)
    else:
        failed.append(relative)
        print("syntax: FAIL " + relative, flush=True)
        print(done.stderr, end="", file=sys.stderr)
if failed:
    sys.exit("syntax: failed: " + " ".join(failed))
print("syntax: ok (%d files)" % len(files))
PY
}

[ $# -ge 1 ] || usage
command=$1
shift
case "$command" in
  lint)
    [ $# -eq 0 ] || usage
    lint
    ;;
  configure)
    [ $# -eq 0 ] || usage
    mkdir -p "$SCRATCH/build"
    sdk_python configure "$SDK" "$BUILD" "$REPO"
    ;;
  syntax)
    [ $# -ge 1 ] || usage
    sdk_python syntax "$SDK" "$BUILD" "$REPO" "$@"
    ;;
  *)
    usage
    ;;
esac

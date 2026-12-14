#!/usr/bin/env bash
# =============================================================================
#  Parallel computing course (ENSAI) — environment setup for macOS and Linux
#  Written by an AI agent (Claude). Problem? Email setup.log to emmanuel.pilliat@ensai.fr
#  Compatible with the bash 3.2 shipped with macOS (no bash 4 features).
# =============================================================================
#  Run in a terminal:
#      bash setup.sh                 # install what is missing, then check
#      bash setup.sh --check         # only check, install nothing
#
#  Options:
#      --with-torch    also install PyTorch (GPU session; ~200 MB CPU build,
#                      ~2.5 GB with CUDA on Linux + NVIDIA)
#      --with-llm      also install transformers (optional LLM activity; implies --with-torch)
#      --no-pluto      skip Pluto (Julia reference notebooks)
#      --no-jupyter    skip JupyterLab (VS Code notebooks still work)
#      --no-vscode     do not touch VS Code extensions
#
#  What it does (never needs sudo / administrator rights):
#    Julia  : keeps an existing Julia >= 1.10; otherwise uses juliaup (installs it
#             if needed); falls back to a portable Julia in ~/.local.
#             Adds only the missing packages to the default environment.
#    Python : creates ONE course environment in ~/parallel_computing/.venv with
#             Python 3.12 (via uv). Your other Pythons / conda are not modified.
#             Installs only the missing packages.
#    Threads: sets JULIA_NUM_THREADS=auto in your shell start-up files.
#  Safe to run several times. Log: ~/parallel_computing/setup.log
# =============================================================================

set -u

# ----------------------------------------------------------------- settings --
COURSE_DIR="${PARALLEL_COURSE_DIR:-$HOME/parallel_computing}"
VENV="$COURSE_DIR/.venv"
VENV_PY="$VENV/bin/python"
PY_VERSION="3.12"            # numba-compatible, stable
JULIA_MIN="1.10"
LOG="$COURSE_DIR/setup.log"
KERNEL_NAME="parallel-course"

JULIA_PKGS=(BenchmarkTools)
PY_PKGS=(numpy numba matplotlib threadpoolctl ipykernel)   # pip names
PY_MODS=(numpy numba matplotlib threadpoolctl ipykernel)   # import names

CHECK_ONLY=0; WITH_TORCH=0; WITH_LLM=0; WITH_PLUTO=1; WITH_JUPYTER=1; WITH_VSCODE=1
for arg in ${1+"$@"}; do   # ${1+...}: safe with set -u on bash 3.2
  case "$arg" in
    --check)       CHECK_ONLY=1 ;;
    --with-torch)  WITH_TORCH=1 ;;
    --with-llm)    WITH_LLM=1; WITH_TORCH=1 ;;
    --no-pluto)    WITH_PLUTO=0 ;;
    --no-jupyter)  WITH_JUPYTER=0 ;;
    --no-vscode)   WITH_VSCODE=0 ;;
    -h|--help)     sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (see --help)"; exit 2 ;;
  esac
done
[ "$WITH_PLUTO" = 1 ]   && JULIA_PKGS+=(Pluto)
[ "$WITH_JUPYTER" = 1 ] && { PY_PKGS+=(jupyterlab); PY_MODS+=(jupyterlab); JULIA_PKGS+=(IJulia); }

mkdir -p "$COURSE_DIR"
: > "$LOG"

# ------------------------------------------------------------------ helpers --
if [ -t 1 ]; then G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; B=$'\e[1m'; N=$'\e[0m'; else G=; Y=; R=; B=; N=; fi
step() { printf '\n%s==> %s%s\n' "$B" "$*" "$N"; echo "==> $*" >>"$LOG"; }
ok()   { printf '  %s[ OK ]%s %s\n' "$G" "$N" "$*"; echo "[ OK ] $*" >>"$LOG"; }
warn() { printf '  %s[WARN]%s %s\n' "$Y" "$N" "$*"; echo "[WARN] $*" >>"$LOG"; }
bad()  { printf '  %s[FAIL]%s %s\n' "$R" "$N" "$*"; echo "[FAIL] $*" >>"$LOG"; }
info() { printf '         %s\n' "$*"; echo "       $*" >>"$LOG"; }
have() { command -v "$1" >/dev/null 2>&1; }
run()  { echo "\$ $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; }   # quiet, logged

# version_ge A B : true if A >= B (numeric, dot separated, no sort -V needed)
version_ge() {
  local IFS=. i
  # shellcheck disable=SC2206
  local -a a=($1) b=($2)
  for i in 0 1 2; do
    local x=${a[i]:-0} y=${b[i]:-0}; x=${x%%[!0-9]*}; y=${y%%[!0-9]*}
    x=${x:-0}; y=${y:-0}
    (( 10#$x > 10#$y )) && return 0; (( 10#$x < 10#$y )) && return 1
  done; return 0
}

download() {  # download URL OUTFILE
  if have curl; then curl -fsSL --retry 3 -o "$2" "$1" 2>>"$LOG"
  elif have wget; then wget -q -O "$2" "$1" 2>>"$LOG"
  else return 1; fi
}

OS="$(uname -s)"; ARCH="$(uname -m)"
# Terminal running under Rosetta reports x86_64 on Apple Silicon: use the real CPU
if [ "$OS" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then ARCH=arm64; fi
HAS_NVIDIA=0
if have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then HAS_NVIDIA=1; fi
[ "$HAS_NVIDIA" = 1 ] && JULIA_PKGS+=(CUDA)

FAILURES=0

# ================================================================== PYTHON ==
find_uv() {
  local c
  for c in "$(command -v uv 2>/dev/null)" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    [ -n "$c" ] && [ -x "$c" ] && "$c" --version >/dev/null 2>&1 && { echo "$c"; return 0; }
  done; return 1
}

# system Python usable for a fallback venv: 3.10 <= version <= 3.13 (numba)
find_system_python() {
  local c v
  for c in python3.12 python3.13 python3.11 python3.10 python3 python; do
    have "$c" || continue
    # macOS: /usr/bin/python3 is a stub that opens an Xcode dialog when the developer tools are missing
    if [ "$OS" = Darwin ] && [ "$(command -v "$c")" = /usr/bin/python3 ] && ! xcode-select -p >/dev/null 2>&1; then continue; fi
    v="$("$c" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null)" || continue
    if version_ge "$v" 3.10 && ! version_ge "$v" 3.14; then command -v "$c"; return 0; fi
  done; return 1
}

py_has() { "$VENV_PY" -c "import $1" >/dev/null 2>&1; }

setup_python() {
  step "Python environment ($VENV)"
  local UV=""
  UV="$(find_uv)" && ok "uv found: $UV"

  # 1. the course venv ------------------------------------------------------
  if [ -x "$VENV_PY" ] && "$VENV_PY" -c 'import sys' >/dev/null 2>&1; then
    ok "course environment already exists ($("$VENV_PY" --version 2>&1))"
  else
    [ -e "$VENV" ] && { warn "broken environment found, recreating it"; rm -rf "$VENV"; }
    if [ -z "$UV" ]; then
      info "installing uv (fast Python installer, user-level, no admin)..."
      if download https://astral.sh/uv/install.sh "$COURSE_DIR/uv-install.sh" \
         && UV_NO_MODIFY_PATH=1 run sh "$COURSE_DIR/uv-install.sh"; then
        UV="$(find_uv)" && ok "uv installed: $UV"
      fi
      rm -f "$COURSE_DIR/uv-install.sh"
      if [ -z "$UV" ]; then   # astral.sh blocked? get uv from PyPI instead
        local SP0; SP0="$(find_system_python)" || SP0="$(command -v python3 2>/dev/null)" || SP0=""
        if [ -n "$SP0" ] && run "$SP0" -m venv "$COURSE_DIR/.uv-tool" \
           && run "$COURSE_DIR/.uv-tool/bin/python" -m pip install uv; then
          mkdir -p "$HOME/.local/bin"; ln -sf "$COURSE_DIR/.uv-tool/bin/uv" "$HOME/.local/bin/uv"
          UV="$(find_uv)" && ok "uv installed from PyPI: $UV"
        fi
      fi
    fi
    if [ -n "$UV" ]; then
      info "creating the environment with Python $PY_VERSION (downloaded by uv if needed)..."
      run "$UV" venv --python "$PY_VERSION" "$VENV" \
        || UV_NATIVE_TLS=1 run "$UV" venv --python "$PY_VERSION" "$VENV"   # school proxy / custom certificates
    fi
    if [ ! -x "$VENV_PY" ]; then
      local SP; SP="$(find_system_python)" || SP=""
      if [ -n "$SP" ]; then
        warn "uv unavailable; using system Python $SP"
        if ! run "$SP" -m venv "$VENV"; then
          bad "could not create a virtual environment with $SP"
          [ "$OS" = Linux ] && info "Debian/Ubuntu: sudo apt install python3-venv   then run this script again"
          FAILURES=$((FAILURES+1)); return
        fi
      else
        bad "no usable Python (3.10–3.13) and uv could not be installed (network/proxy?)"
        info "Install Python 3.12 from https://www.python.org/downloads/ then run this script again"
        FAILURES=$((FAILURES+1)); return
      fi
    fi
    ok "environment created ($("$VENV_PY" --version 2>&1))"
  fi

  # 2. missing packages only ------------------------------------------------
  local missing="" i=0
  while [ "$i" -lt "${#PY_MODS[*]}" ]; do
    if py_has "${PY_MODS[$i]}"; then ok "${PY_MODS[$i]} already installed"; else missing="$missing ${PY_PKGS[$i]}"; fi
    i=$((i+1))
  done
  if [ -n "$missing" ]; then
    info "installing:$missing"
    # shellcheck disable=SC2086  # intentional word splitting
    py_install $missing || { bad "pip install failed (see $LOG)"; FAILURES=$((FAILURES+1)); }
  fi

  if [ "$WITH_TORCH" = 1 ]; then
    if py_has torch; then ok "torch already installed"
    else
      info "installing PyTorch (large download)..."
      if [ "$OS" = Linux ] && [ "$HAS_NVIDIA" = 0 ]; then
        py_install --index-url https://download.pytorch.org/whl/cpu torch   # CPU build: ~200 MB instead of ~2.5 GB
      else
        py_install torch   # Linux+NVIDIA: CUDA build; macOS: Metal-capable build
      fi || { bad "PyTorch install failed"; FAILURES=$((FAILURES+1)); }
    fi
  fi
  if [ "$WITH_LLM" = 1 ]; then
    py_has transformers && ok "transformers already installed" \
      || py_install "transformers>=4.56,<5" || { bad "transformers install failed"; FAILURES=$((FAILURES+1)); }
  fi

  # 3. Jupyter / VS Code kernel ---------------------------------------------
  if py_has ipykernel; then
    run "$VENV_PY" -m ipykernel install --user --name "$KERNEL_NAME" \
        --display-name "Python (parallel course)" \
      && ok "kernel 'Python (parallel course)' registered for Jupyter / VS Code"
  fi
}

py_install() {
  local UV; UV="$(find_uv)" || UV=""
  if [ -n "$UV" ]; then
    run "$UV" pip install --python "$VENV_PY" "$@" \
      || UV_NATIVE_TLS=1 run "$UV" pip install --python "$VENV_PY" "$@"
  else
    run "$VENV_PY" -m pip install --upgrade pip
    run "$VENV_PY" -m pip install "$@"
  fi
}

# =================================================================== JULIA ==
JULIA=""
julia_version() { "$1" --startup-file=no -e 'print(VERSION)' 2>/dev/null; }

find_julia() {
  local c v
  for c in "$(command -v julia 2>/dev/null)" "$HOME/.juliaup/bin/julia" "$HOME/.local/bin/julia"; do
    [ -n "$c" ] && [ -x "$c" ] || continue
    v="$(julia_version "$c")" || continue
    version_ge "$v" "$JULIA_MIN" && { echo "$c"; return 0; }
  done; return 1
}

find_juliaup() {
  local c
  for c in "$(command -v juliaup 2>/dev/null)" "$HOME/.juliaup/bin/juliaup"; do
    [ -n "$c" ] && [ -x "$c" ] && { echo "$c"; return 0; }
  done; return 1
}

install_portable_julia() {   # last resort: official tarball, latest stable release
  local py="$VENV_PY"; [ -x "$py" ] || py="$(find_system_python)" || return 1
  local triplet
  case "$OS-$ARCH" in
    Linux-x86_64)  triplet="x86_64-linux-gnu" ;;
    Linux-aarch64) triplet="aarch64-linux-gnu" ;;
    Darwin-arm64)  triplet="aarch64-apple-darwin14" ;;
    Darwin-x86_64) triplet="x86_64-apple-darwin14" ;;
    *) return 1 ;;
  esac
  download https://julialang-s3.julialang.org/bin/versions.json "$COURSE_DIR/versions.json" || return 1
  local url="" ver="" pyfile="$COURSE_DIR/pick_julia.py"
  cat >"$pyfile" <<'EOF'
import json, sys
data = json.load(open(sys.argv[1])); trip = sys.argv[2]
def key(v): return tuple(int(x) for x in v.split("."))
for v in sorted((v for v in data if data[v]["stable"] and "-" not in v), key=key, reverse=True):
    for f in data[v]["files"]:
        if f["triplet"] == trip and f["extension"] == "tar.gz" and f["kind"] == "archive":
            print(v, f["url"]); sys.exit()
EOF
  read -r ver url <<<"$("$py" "$pyfile" "$COURSE_DIR/versions.json" "$triplet" 2>>"$LOG")"
  rm -f "$COURSE_DIR/versions.json" "$pyfile"
  [ -n "${url:-}" ] || return 1
  info "downloading portable Julia $ver..."
  local dest="$HOME/.local/julia-$ver"
  mkdir -p "$dest" "$HOME/.local/bin"
  download "$url" "$COURSE_DIR/julia.tar.gz" && tar -xzf "$COURSE_DIR/julia.tar.gz" -C "$dest" --strip-components=1 || return 1
  rm -f "$COURSE_DIR/julia.tar.gz"
  ln -sf "$dest/bin/julia" "$HOME/.local/bin/julia"
  add_to_shell_rc 'export PATH="$HOME/.local/bin:$PATH"'
}

setup_julia() {
  step "Julia"
  local old; old="$(command -v julia 2>/dev/null)" || old=""
  if JULIA="$(find_julia)"; then
    ok "Julia $(julia_version "$JULIA") found: $JULIA"
  else
    [ -n "$old" ] && warn "Julia at $old is older than $JULIA_MIN; installing a recent one next to it"
    local JU; JU="$(find_juliaup)" || JU=""
    if [ -z "$JU" ]; then
      info "installing juliaup (official Julia installer, user-level)..."
      if download https://install.julialang.org "$COURSE_DIR/juliaup-install.sh"; then
        run sh "$COURSE_DIR/juliaup-install.sh" --yes
      fi
      rm -f "$COURSE_DIR/juliaup-install.sh"
      JU="$(find_juliaup)" || JU=""
    fi
    if [ -n "$JU" ]; then
      ok "juliaup: $JU"
      run "$JU" add release; run "$JU" default release
    fi
    JULIA="$(find_julia)" || { warn "juliaup did not work; trying a portable Julia";
                               install_portable_julia; JULIA="$(find_julia)"; } || JULIA=""
    if [ -z "$JULIA" ]; then
      bad "could not install Julia (network/proxy?). Manual install: https://julialang.org/downloads/"
      FAILURES=$((FAILURES+1)); return
    fi
    ok "Julia $(julia_version "$JULIA") installed: $JULIA"
    if [ -n "$old" ] && [ "$(command -v julia)" != "$JULIA" ]; then
      warn "an older 'julia' comes first in your PATH ($old)"
      info "open a NEW terminal; if 'julia --version' is still old, remove $old or put $(dirname "$JULIA") first"
    fi
  fi

  # missing packages only, in the default environment (works from VS Code, the REPL, Pluto)
  info "checking packages: ${JULIA_PKGS[*]}"
  local list; list="$(printf '"%s",' "${JULIA_PKGS[@]}")"
  if run "$JULIA" --startup-file=no -e "
      using Pkg; Pkg.activate()                       # default environment @v1.x
      want = [${list%,}]
      have = Set(keys(Pkg.project().dependencies))
      miss = filter(p -> !(p in have), want)
      foreach(p -> println(\"already installed: \", p), setdiff(want, miss))
      isempty(miss) || (println(\"adding: \", join(miss, \", \")); Pkg.add(miss))
      Pkg.precompile()
      if \"IJulia\" in want
        try; @eval using IJulia; IJulia.installkernel(\"Julia\"); catch e; @warn e; end
      end"; then
    ok "Julia packages ready: ${JULIA_PKGS[*]}"
  else
    bad "Julia package installation failed (see $LOG)"; FAILURES=$((FAILURES+1))
  fi
}

# ============================================================ THREADS / RC ==
MARK_BEGIN="# >>> parallel computing course >>>"
MARK_END="# <<< parallel computing course <<<"
add_to_shell_rc() {   # add one line inside our marked block, in each start-up file
  local line="$1" f files=("$HOME/.profile")
  [ -f "$HOME/.bashrc" ] || [ "$OS" = Linux ] && files+=("$HOME/.bashrc")
  [ -f "$HOME/.bash_profile" ] && files+=("$HOME/.bash_profile")
  [ -f "$HOME/.zshrc" ] || [ "$OS" = Darwin ] && files+=("$HOME/.zshrc")
  for f in "${files[@]}"; do
    touch "$f"
    grep -qF "$line" "$f" && continue
    if grep -qF "$MARK_BEGIN" "$f"; then
      # insert just before the end marker (portable sed)
      awk -v l="$line" -v e="$MARK_END" '$0==e{print l} {print}' "$f" >"$f.tmp" && mv "$f.tmp" "$f"
    else
      printf '\n%s\n%s\n%s\n' "$MARK_BEGIN" "$line" "$MARK_END" >>"$f"
    fi
  done
}

setup_threads() {
  step "Julia threads"
  if [ -n "${JULIA_NUM_THREADS:-}" ] && [ "${JULIA_NUM_THREADS}" != auto ]; then
    warn "JULIA_NUM_THREADS is already set to '$JULIA_NUM_THREADS' — left unchanged"
  else
    add_to_shell_rc 'export JULIA_NUM_THREADS=auto'
    export JULIA_NUM_THREADS=auto
    ok "JULIA_NUM_THREADS=auto (one thread per logical core) — active in NEW terminals"
  fi
}

# ================================================================= VS CODE ==
setup_vscode() {
  [ "$WITH_VSCODE" = 1 ] || return
  step "VS Code extensions"
  local CODE="" c
  if have code; then CODE=code
  else
    for c in "/Applications/Visual Studio Code.app" "$HOME/Applications/Visual Studio Code.app"; do
      [ -x "$c/Contents/Resources/app/bin/code" ] && { CODE="$c/Contents/Resources/app/bin/code"; break; }
    done
  fi
  [ -n "$CODE" ] || { info "VS Code not found — skipped (optional)"; return; }
  local have_ext e; have_ext="$("$CODE" --list-extensions 2>/dev/null | tr 'A-Z' 'a-z')"
  for e in julialang.language-julia ms-python.python ms-toolsai.jupyter; do
    if grep -qx "$e" <<<"$have_ext"; then ok "$e already installed"
    elif run "$CODE" --install-extension "$e"; then ok "$e installed"
    else warn "could not install $e"; fi
  done
}

# ================================================================ DIAGNOSE ==
diagnose() {
  step "Check"
  local core_fail=0
  # Julia
  local J="${JULIA:-}"; [ -n "$J" ] || J="$(find_julia)" || J=""
  if [ -z "$J" ]; then bad "Julia >= $JULIA_MIN not found"; core_fail=1
  else
    local out
    out="$(JULIA_NUM_THREADS=auto "$J" --startup-file=no -e '
      using Pkg; Pkg.activate()
      print("version=", VERSION, ";threads=", Threads.nthreads(), ";cores=", Sys.CPU_THREADS)
      for p in ("BenchmarkTools",)
        try; @eval using $(Symbol(p)); print(";", p, "=ok") catch; print(";", p, "=missing") end
      end' 2>>"$LOG")"
    ok "Julia: $J  ($out)"
    [[ "$out" == *"BenchmarkTools=ok"* ]] || { bad "BenchmarkTools cannot be loaded"; core_fail=1; }
    [[ "$out" == *"threads=1;"* ]] && warn "Julia runs with 1 thread: open a NEW terminal (or start with julia --threads=auto)"
    if [ "$HAS_NVIDIA" = 1 ]; then
      if "$J" --startup-file=no -e 'using CUDA; exit(CUDA.functional() ? 0 : 1)' >>"$LOG" 2>&1
      then ok "CUDA.jl works with your NVIDIA GPU"; else warn "NVIDIA GPU found but CUDA.jl not functional (GPU session: use Colab)"; fi
    elif [ "$OS" = Darwin ]; then info "Mac: no NVIDIA GPU (normal) — the GPU session runs on Colab"
    else info "no NVIDIA GPU: GPU session on Colab or with the reference data (normal)"; fi
  fi
  # Python
  if [ ! -x "$VENV_PY" ]; then bad "course Python environment missing ($VENV)"; core_fail=1
  else
    ok "Python: $VENV_PY ($("$VENV_PY" --version 2>&1))"
    local m
    for m in "${PY_MODS[@]}"; do
      py_has "$m" && ok "  $m" || { bad "  $m missing"; core_fail=1; }
    done
    [ "$WITH_TORCH" = 1 ] && { py_has torch && ok "  torch" || warn "  torch missing"; }
    if "$VENV_PY" -c 'from numba import njit
@njit
def f(n):
    s = 0
    for i in range(n): s += i
    return s
assert f(10) == 45' >>"$LOG" 2>&1; then ok "numba compiles a function"
    else bad "numba cannot compile (see $LOG)"; core_fail=1; fi
  fi
  echo
  if [ "$core_fail" = 0 ] && [ "$FAILURES" = 0 ]; then
    printf '%sAll set.%s\n' "$G$B" "$N"
    echo "  • Julia:  open a NEW terminal, then: julia            (threads: Threads.nthreads())"
    echo "  • Python: VS Code → select kernel 'Python (parallel course)'"
    echo "            or terminal: $VENV/bin/python"
    [ "$WITH_JUPYTER" = 1 ] && echo "            JupyterLab: $VENV/bin/jupyter lab"
  else
    printf '%sSomething is missing.%s Email the [FAIL] lines and %s\n' "$R$B" "$N" "$LOG"
    echo "  to emmanuel.pilliat@ensai.fr (this script was written by an AI agent and will be fixed)."
    echo "  Meanwhile, the notebooks run on Colab (links in the slide footer)."
    return 1
  fi
}

# ==================================================================== MAIN ==
printf '%sParallel computing course — setup (%s %s)%s\n' "$B" "$OS" "$ARCH" "$N"
info "log file: $LOG"
[ "$HAS_NVIDIA" = 1 ] && info "NVIDIA GPU detected: CUDA.jl will be added"
if [ "$CHECK_ONLY" = 0 ]; then
  setup_python      # first: its Python is also used to read Julia's release list if needed
  setup_julia
  setup_threads
  setup_vscode
fi
diagnose

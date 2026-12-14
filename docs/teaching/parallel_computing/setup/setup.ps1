<#
=============================================================================
 Parallel computing course (ENSAI) - environment setup for Windows
 Written by an AI agent (Claude). Problem? Email setup.log to emmanuel.pilliat@ensai.fr
=============================================================================
 Run in PowerShell (no administrator rights needed):
     powershell -ExecutionPolicy Bypass -File setup.ps1           # install what is missing, then check
     powershell -ExecutionPolicy Bypass -File setup.ps1 -Check    # only check, install nothing

 Options:
     -WithTorch   also install PyTorch (GPU session; CPU build ~200 MB, CUDA build ~2.5 GB)
     -WithLlm     also install transformers (optional LLM activity; implies -WithTorch)
     -NoPluto     skip Pluto (Julia reference notebooks)
     -NoJupyter   skip JupyterLab (VS Code notebooks still work)
     -NoVSCode    do not touch VS Code extensions

 What it does:
   Julia  : keeps an existing Julia >= 1.10; otherwise uses juliaup (Microsoft Store
            via winget); falls back to a portable Julia in %LOCALAPPDATA%\Programs.
            Adds only the missing packages to the default environment.
   Python : creates ONE course environment in %USERPROFILE%\parallel_computing\.venv
            with Python 3.12 (via uv). Other Pythons / Anaconda are not modified.
            Installs only the missing packages.
   Threads: sets the user variable JULIA_NUM_THREADS=auto.
 Safe to run several times. Log: %USERPROFILE%\parallel_computing\setup.log
 Compatible with Windows PowerShell 5.1 and PowerShell 7.
=============================================================================
#>
[CmdletBinding()]
param(
    [switch]$Check, [switch]$WithTorch, [switch]$WithLlm,
    [switch]$NoPluto, [switch]$NoJupyter, [switch]$NoVSCode
)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'          # much faster Invoke-WebRequest on PS 5.1
try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch {}

# ------------------------------------------------------------------ settings --
if ($env:PARALLEL_COURSE_DIR) { $CourseDir = $env:PARALLEL_COURSE_DIR } else { $CourseDir = Join-Path $env:USERPROFILE 'parallel_computing' }
$Venv       = Join-Path $CourseDir '.venv'
$VenvPy     = Join-Path $Venv 'Scripts\python.exe'
$PyVersion  = '3.12'
$JuliaMin   = [version]'1.10'
$Log        = Join-Path $CourseDir 'setup.log'
$KernelName = 'parallel-course'
if ($WithLlm) { $WithTorch = $true }

$JuliaPkgs = @('BenchmarkTools')
$PyPkgs    = @('numpy', 'numba', 'matplotlib', 'threadpoolctl', 'ipykernel')   # pip name = import name here
if (-not $NoPluto)   { $JuliaPkgs += 'Pluto' }
if (-not $NoJupyter) { $PyPkgs += 'jupyterlab'; $JuliaPkgs += 'IJulia' }

New-Item -ItemType Directory -Force -Path $CourseDir | Out-Null
Set-Content -Path $Log -Value "setup $(Get-Date -Format s)" -Encoding UTF8
$script:Failures = 0

# ------------------------------------------------------------------- helpers --
function Step($m) { Write-Host ""; Write-Host "==> $m" -ForegroundColor White; Add-Content $Log "==> $m" }
function Ok($m)   { Write-Host "  [ OK ] " -ForegroundColor Green -NoNewline; Write-Host $m; Add-Content $Log "[ OK ] $m" }
function Warn($m) { Write-Host "  [WARN] " -ForegroundColor Yellow -NoNewline; Write-Host $m; Add-Content $Log "[WARN] $m" }
function Bad($m)  { Write-Host "  [FAIL] " -ForegroundColor Red -NoNewline; Write-Host $m; Add-Content $Log "[FAIL] $m"; $script:Failures++ }
function Info($m) { Write-Host "         $m"; Add-Content $Log "       $m" }

# Run a native program quietly; output goes to the log. Returns $true on exit code 0.
function Invoke-Logged {
    param([string]$Exe, [string[]]$Arguments)
    Add-Content $Log "`$ $Exe $($Arguments -join ' ')"
    try { & $Exe @Arguments *>> $Log } catch { Add-Content $Log $_; return $false }
    return ($LASTEXITCODE -eq 0)
}

function Get-Download([string]$Url, [string]$OutFile) {
    try { Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -ErrorAction Stop; return $true }
    catch { Add-Content $Log "download failed: $Url : $_"; return $false }
}

function ConvertTo-Version([string]$s) {
    if ($s -match '(\d+)\.(\d+)(\.(\d+))?') { return [version]("$($Matches[1]).$($Matches[2]).$(if ($Matches[4]) { $Matches[4] } else { 0 })") }
    return $null
}

function Add-UserPath([string]$Dir) {
    $p = [Environment]::GetEnvironmentVariable('Path', 'User'); if (-not $p) { $p = '' }
    if (($p -split ';') -notcontains $Dir) {
        [Environment]::SetEnvironmentVariable('Path', ($Dir + ';' + $p).TrimEnd(';'), 'User')
    }
    if (($env:Path -split ';') -notcontains $Dir) { $env:Path = "$Dir;$env:Path" }
}

# A real python.exe (not the Microsoft Store placeholder in WindowsApps)
function Test-RealExe([string]$Path) { return ($Path -and (Test-Path $Path) -and ($Path -notlike '*\WindowsApps\python*.exe')) }

$HasNvidia = $false
$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvsmi) { & $nvsmi.Source -L *> $null; if ($LASTEXITCODE -eq 0) { $HasNvidia = $true } }
if ($HasNvidia) { $JuliaPkgs += 'CUDA' }

# ==================================================================== PYTHON ==
function Find-Uv {
    $c = @()
    $g = Get-Command uv -ErrorAction SilentlyContinue; if ($g) { $c += $g.Source }
    $c += (Join-Path $env:USERPROFILE '.local\bin\uv.exe'), (Join-Path $env:USERPROFILE '.cargo\bin\uv.exe'), (Join-Path $CourseDir '.uv-tool\Scripts\uv.exe')
    foreach ($x in $c) { if ($x -and (Test-Path $x)) { & $x --version *> $null; if ($LASTEXITCODE -eq 0) { return $x } } }
    return $null
}

# System Python 3.10-3.13 (numba) for the fallback route; returns @(exe, extra args)
function Find-SystemPython {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        foreach ($v in '3.12', '3.13', '3.11', '3.10') {
            & $py.Source "-$v" -c "import sys" *> $null
            if ($LASTEXITCODE -eq 0) { return ,@($py.Source, "-$v") }
        }
    }
    foreach ($name in 'python', 'python3') {
        foreach ($g in @(Get-Command $name -All -ErrorAction SilentlyContinue)) {
            if (-not (Test-RealExe $g.Source)) { continue }
            $out = & $g.Source -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null
            $ver = ConvertTo-Version "$out"
            if ($ver -and $ver -ge [version]'3.10' -and $ver -lt [version]'3.14') { return ,@($g.Source) }
        }
    }
    return $null
}

function Test-PyModule([string]$Mod) { & $VenvPy -c "import $Mod" *> $null; return ($LASTEXITCODE -eq 0) }

function Install-PyPackages([string[]]$Pkgs) {
    $uv = Find-Uv
    if ($uv) {
        if (Invoke-Logged $uv (@('pip', 'install', '--python', $VenvPy) + $Pkgs)) { return $true }
        $env:UV_NATIVE_TLS = '1'   # school proxy / custom certificates
        $r = Invoke-Logged $uv (@('pip', 'install', '--python', $VenvPy) + $Pkgs)
        Remove-Item Env:\UV_NATIVE_TLS -ErrorAction SilentlyContinue
        return $r
    }
    Invoke-Logged $VenvPy @('-m', 'pip', 'install', '--upgrade', 'pip') | Out-Null
    return (Invoke-Logged $VenvPy (@('-m', 'pip', 'install') + $Pkgs))
}

function Setup-Python {
    Step "Python environment ($Venv)"
    $uv = Find-Uv
    if ($uv) { Ok "uv found: $uv" }

    # 1. the course venv ------------------------------------------------------
    $venvOk = $false
    if (Test-Path $VenvPy) { & $VenvPy -c "import sys" *> $null; $venvOk = ($LASTEXITCODE -eq 0) }
    if ($venvOk) {
        Ok "course environment already exists ($(& $VenvPy --version 2>&1))"
    } else {
        if (Test-Path $Venv) { Warn 'broken environment found, recreating it'; Remove-Item -Recurse -Force $Venv }
        if (-not $uv) {
            Info 'installing uv (fast Python installer, user-level, no admin)...'
            $env:UV_NO_MODIFY_PATH = '1'
            Invoke-Logged 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', 'irm https://astral.sh/uv/install.ps1 | iex') | Out-Null
            Remove-Item Env:\UV_NO_MODIFY_PATH -ErrorAction SilentlyContinue
            $uv = Find-Uv
            if ($uv) { Ok "uv installed: $uv" }
            if (-not $uv) {                     # astral.sh blocked? get uv from PyPI instead
                $sp = Find-SystemPython
                if ($sp) {
                    $tool = Join-Path $CourseDir '.uv-tool'
                    $spArgs = @(); if ($sp.Count -gt 1) { $spArgs = @($sp[1]) }
                    if ((Invoke-Logged $sp[0] ($spArgs + @('-m', 'venv', $tool))) -and
                        (Invoke-Logged (Join-Path $tool 'Scripts\python.exe') @('-m', 'pip', 'install', 'uv'))) {
                        $uv = Find-Uv; if ($uv) { Ok "uv installed from PyPI: $uv" }
                    }
                }
            }
        }
        if ($uv) {
            Info "creating the environment with Python $PyVersion (downloaded by uv if needed)..."
            if (-not (Invoke-Logged $uv @('venv', '--python', $PyVersion, $Venv))) {
                $env:UV_NATIVE_TLS = '1'
                Invoke-Logged $uv @('venv', '--python', $PyVersion, $Venv) | Out-Null
                Remove-Item Env:\UV_NATIVE_TLS -ErrorAction SilentlyContinue
            }
        }
        if (-not (Test-Path $VenvPy)) {
            $sp = Find-SystemPython
            if ($sp) {
                Warn "uv unavailable; using system Python $($sp -join ' ')"
                $spArgs = @(); if ($sp.Count -gt 1) { $spArgs = @($sp[1]) }
                if (-not (Invoke-Logged $sp[0] ($spArgs + @('-m', 'venv', $Venv)))) { Bad 'could not create a virtual environment'; return }
            } else {
                Bad 'no usable Python (3.10-3.13) and uv could not be installed (network/proxy?)'
                Info 'Install Python 3.12 from https://www.python.org/downloads/ (tick "Add to PATH"), then run this script again'
                return
            }
        }
        Ok "environment created ($(& $VenvPy --version 2>&1))"
    }

    # 2. missing packages only ------------------------------------------------
    $missing = @()
    foreach ($p in $PyPkgs) { if (Test-PyModule $p) { Ok "$p already installed" } else { $missing += $p } }
    if ($missing.Count -gt 0) {
        Info "installing: $($missing -join ' ')"
        if (-not (Install-PyPackages $missing)) { Bad "pip install failed (see $Log)" }
    }
    if ($WithTorch) {
        if (Test-PyModule 'torch') { Ok 'torch already installed' }
        else {
            Info 'installing PyTorch (large download)...'
            if ($HasNvidia) { $r = Install-PyPackages @('torch', '--index-url', 'https://download.pytorch.org/whl/cu126') }
            else            { $r = Install-PyPackages @('torch') }        # Windows PyPI build = CPU build
            if (-not $r) { Bad 'PyTorch install failed' }
        }
    }
    if ($WithLlm) {
        if (Test-PyModule 'transformers') { Ok 'transformers already installed' }
        elseif (-not (Install-PyPackages @('transformers>=4.56,<5'))) { Bad 'transformers install failed' }
    }

    # 3. Jupyter / VS Code kernel ---------------------------------------------
    if (Test-PyModule 'ipykernel') {
        if (Invoke-Logged $VenvPy @('-m', 'ipykernel', 'install', '--user', '--name', $KernelName, '--display-name', 'Python (parallel course)')) {
            Ok "kernel 'Python (parallel course)' registered for Jupyter / VS Code"
        }
    }
}

# ===================================================================== JULIA ==
$script:Julia = $null
function Get-JuliaVersion([string]$Exe) {
    $out = & $Exe --startup-file=no -e 'print(VERSION)' 2>$null
    if ($LASTEXITCODE -ne 0) { return $null }
    return (ConvertTo-Version "$out")
}

function Find-Julia {
    $c = @()
    foreach ($g in @(Get-Command julia -All -ErrorAction SilentlyContinue)) { $c += $g.Source }
    $c += (Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps\julia.exe')
    $c += @(Get-ChildItem -Path (Join-Path $env:LOCALAPPDATA 'Programs') -Filter 'Julia*' -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName 'bin\julia.exe' })
    foreach ($x in $c) {
        if (-not ($x -and (Test-Path $x))) { continue }
        $v = Get-JuliaVersion $x
        if ($v -and $v -ge $JuliaMin) { return $x }
    }
    return $null
}

function Find-Juliaup {
    $g = Get-Command juliaup -ErrorAction SilentlyContinue; if ($g) { return $g.Source }
    $x = Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps\juliaup.exe'; if (Test-Path $x) { return $x }
    return $null
}

function Install-PortableJulia {   # last resort: official zip of the latest stable release
    $json = Join-Path $CourseDir 'versions.json'
    if (-not (Get-Download 'https://julialang-s3.julialang.org/bin/versions.json' $json)) { return $false }
    $data = Get-Content $json -Raw | ConvertFrom-Json
    Remove-Item $json -ErrorAction SilentlyContinue
    $best = $null; $bestV = $null
    foreach ($prop in $data.PSObject.Properties) {
        if (-not $prop.Value.stable -or $prop.Name -like '*-*') { continue }
        $v = ConvertTo-Version $prop.Name
        if ($bestV -and $v -le $bestV) { continue }
        $f = $prop.Value.files | Where-Object { $_.triplet -eq 'x86_64-w64-mingw32' -and $_.extension -eq 'zip' -and $_.kind -eq 'archive' } | Select-Object -First 1
        if ($f) { $best = $f; $bestV = $v }
    }
    if (-not $best) { return $false }
    Info "downloading portable Julia $bestV..."
    $zip = Join-Path $CourseDir 'julia.zip'
    $dest = Join-Path $env:LOCALAPPDATA "Programs\Julia-$bestV"
    if (-not (Get-Download $best.url $zip)) { return $false }
    $tmp = Join-Path $CourseDir 'julia-unzip'
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    try { Expand-Archive -Path $zip -DestinationPath $tmp -Force -ErrorAction Stop } catch { Add-Content $Log $_; return $false }
    $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
    Remove-Item -Recurse -Force $dest -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    Move-Item $inner.FullName $dest
    Remove-Item -Recurse -Force $tmp, $zip -ErrorAction SilentlyContinue
    Add-UserPath (Join-Path $dest 'bin')
    return $true
}

function Setup-Julia {
    Step 'Julia'
    $old = Get-Command julia -ErrorAction SilentlyContinue
    $script:Julia = Find-Julia
    if ($script:Julia) {
        Ok "Julia $(Get-JuliaVersion $script:Julia) found: $script:Julia"
    } else {
        if ($old) { Warn "Julia at $($old.Source) is older than $JuliaMin; installing a recent one next to it" }
        $ju = Find-Juliaup
        if (-not $ju) {
            $wg = Get-Command winget -ErrorAction SilentlyContinue
            if ($wg) {
                Info 'installing juliaup (official Julia installer) from the Microsoft Store via winget...'
                Invoke-Logged $wg.Source @('install', '--id', '9NJNWW8PVKMN', '-e', '--source', 'msstore',
                    '--accept-package-agreements', '--accept-source-agreements', '--silent') | Out-Null
                $ju = Find-Juliaup
            } else { Info 'winget not available' }
        }
        if ($ju) {
            Ok "juliaup: $ju"
            Invoke-Logged $ju @('add', 'release') | Out-Null
            Invoke-Logged $ju @('default', 'release') | Out-Null
            $script:Julia = Find-Julia
        }
        if (-not $script:Julia) {
            Warn 'juliaup did not work (Store blocked?); trying a portable Julia'
            if (Install-PortableJulia) { $script:Julia = Find-Julia }
        }
        if (-not $script:Julia) { Bad 'could not install Julia (network/proxy?). Manual install: https://julialang.org/downloads/'; return }
        Ok "Julia $(Get-JuliaVersion $script:Julia) installed: $script:Julia"
        $now = Get-Command julia -ErrorAction SilentlyContinue
        if ($old -and $now -and ($now.Source -ne $script:Julia)) {
            Warn "an older 'julia' comes first in your PATH ($($old.Source))"
            Info 'open a NEW terminal; if "julia --version" is still old, uninstall it (Settings > Apps)'
        }
    }

    # missing packages only, default environment (works from VS Code, the REPL, Pluto).
    # Code goes through a file: Windows PowerShell 5.1 mangles quotes in -e arguments.
    Info "checking packages: $($JuliaPkgs -join ' ')"
    $list = ($JuliaPkgs | ForEach-Object { '"' + $_ + '"' }) -join ', '
    $jl = Join-Path $CourseDir 'setup_packages.jl'
    Set-Content -Path $jl -Encoding ASCII -Value @"
using Pkg; Pkg.activate()                      # default environment @v1.x
want = [$list]
have = Set(keys(Pkg.project().dependencies))
miss = filter(p -> !(p in have), want)
foreach(p -> println("already installed: ", p), setdiff(want, miss))
isempty(miss) || (println("adding: ", join(miss, ", ")); Pkg.add(miss))
Pkg.precompile()
if "IJulia" in want
    try; @eval using IJulia; IJulia.installkernel("Julia"); catch e; @warn e; end
end
"@
    if (Invoke-Logged $script:Julia @('--startup-file=no', $jl)) { Ok "Julia packages ready: $($JuliaPkgs -join ' ')" }
    else { Bad "Julia package installation failed (see $Log)" }
    Remove-Item $jl -ErrorAction SilentlyContinue
}

# =================================================================== THREADS ==
function Setup-Threads {
    Step 'Julia threads'
    $cur = [Environment]::GetEnvironmentVariable('JULIA_NUM_THREADS', 'User')
    if ($cur -and $cur -ne 'auto') { Warn "JULIA_NUM_THREADS is already set to '$cur' - left unchanged"; return }
    [Environment]::SetEnvironmentVariable('JULIA_NUM_THREADS', 'auto', 'User')
    $env:JULIA_NUM_THREADS = 'auto'
    Ok 'JULIA_NUM_THREADS=auto (one thread per logical core) - active in NEW terminals and VS Code windows'
}

# =================================================================== VS CODE ==
function Setup-VSCode {
    if ($NoVSCode) { return }
    Step 'VS Code extensions'
    $code = $null
    $g = Get-Command code -ErrorAction SilentlyContinue; if ($g) { $code = $g.Source }
    foreach ($x in (Join-Path $env:LOCALAPPDATA 'Programs\Microsoft VS Code\bin\code.cmd'), (Join-Path $env:ProgramFiles 'Microsoft VS Code\bin\code.cmd')) {
        if (-not $code -and (Test-Path $x)) { $code = $x }
    }
    if (-not $code) { Info 'VS Code not found - skipped (optional)'; return }
    $have = @(& $code --list-extensions 2>$null) | ForEach-Object { $_.ToLower() }
    foreach ($e in 'julialang.language-julia', 'ms-python.python', 'ms-toolsai.jupyter') {
        if ($have -contains $e) { Ok "$e already installed" }
        elseif (Invoke-Logged $code @('--install-extension', $e)) { Ok "$e installed" }
        else { Warn "could not install $e" }
    }
}

# ================================================================== DIAGNOSE ==
function Invoke-Diagnose {
    Step 'Check'
    $core = $true
    $j = $script:Julia; if (-not $j) { $j = Find-Julia }
    if (-not $j) { Bad "Julia >= $JuliaMin not found"; $core = $false }
    else {
        $jl = Join-Path $CourseDir 'setup_check.jl'
        Set-Content -Path $jl -Encoding ASCII -Value @'
using Pkg; Pkg.activate()
print("version=", VERSION, ";threads=", Threads.nthreads(), ";cores=", Sys.CPU_THREADS)
try; @eval using BenchmarkTools; print(";BenchmarkTools=ok") catch; print(";BenchmarkTools=missing") end
'@
        $env:JULIA_NUM_THREADS = 'auto'
        $out = (& $j --startup-file=no $jl 2>>$Log) -join ''
        Ok "Julia: $j  ($out)"
        if ($out -notlike '*BenchmarkTools=ok*') { Bad 'BenchmarkTools cannot be loaded'; $core = $false }
        if ($out -like '*threads=1;*') { Warn 'Julia runs with 1 thread: open a NEW terminal (or start with julia --threads=auto)' }
        if ($HasNvidia) {
            Set-Content -Path $jl -Encoding ASCII -Value 'using CUDA; exit(CUDA.functional() ? 0 : 1)'
            if (Invoke-Logged $j @('--startup-file=no', $jl)) { Ok 'CUDA.jl works with your NVIDIA GPU' }
            else { Warn 'NVIDIA GPU found but CUDA.jl not functional (GPU session: use Colab)' }
        } else { Info 'no NVIDIA GPU: GPU session on Colab or with the reference data (normal)' }
        Remove-Item $jl -ErrorAction SilentlyContinue
    }
    if (-not (Test-Path $VenvPy)) { Bad "course Python environment missing ($Venv)"; $core = $false }
    else {
        Ok "Python: $VenvPy ($(& $VenvPy --version 2>&1))"
        foreach ($m in $PyPkgs) { if (Test-PyModule $m) { Ok "  $m" } else { Bad "  $m missing"; $core = $false } }
        if ($WithTorch) { if (Test-PyModule 'torch') { Ok '  torch' } else { Warn '  torch missing' } }
        $pyf = Join-Path $CourseDir 'setup_check.py'
        Set-Content -Path $pyf -Encoding ASCII -Value @'
from numba import njit
@njit
def f(n):
    s = 0
    for i in range(n):
        s += i
    return s
assert f(10) == 45
'@
        if (Invoke-Logged $VenvPy @($pyf)) { Ok 'numba compiles a function' } else { Bad "numba cannot compile (see $Log)"; $core = $false }
        Remove-Item $pyf -ErrorAction SilentlyContinue
    }
    Write-Host ''
    if ($core -and $script:Failures -eq 0) {
        Write-Host 'All set.' -ForegroundColor Green
        Write-Host '  - Julia:  open a NEW terminal, then: julia            (threads: Threads.nthreads())'
        Write-Host "  - Python: VS Code -> select kernel 'Python (parallel course)'"
        Write-Host "            or terminal: $VenvPy"
        if (-not $NoJupyter) { Write-Host "            JupyterLab: $(Join-Path $Venv 'Scripts\jupyter.exe') lab" }
        return $true
    }
    Write-Host 'Something is missing.' -ForegroundColor Red -NoNewline
    Write-Host " Email the [FAIL] lines and $Log"
    Write-Host '  to emmanuel.pilliat@ensai.fr (this script was written by an AI agent and will be fixed).'
    Write-Host '  Meanwhile, the notebooks run on Colab (links in the slide footer).'
    return $false
}

# ====================================================================== MAIN ==
Write-Host "Parallel computing course - setup (Windows, PowerShell $($PSVersionTable.PSVersion))" -ForegroundColor White
Info "log file: $Log"
if ($HasNvidia) { Info 'NVIDIA GPU detected: CUDA.jl will be added' }
if (-not $Check) {
    Setup-Python      # first: independent of Julia
    Setup-Julia
    Setup-Threads
    Setup-VSCode
}
if (Invoke-Diagnose) { exit 0 } else { exit 1 }

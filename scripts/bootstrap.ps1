param([ValidateSet('setup','run','train','analyze','check','test')][string]$Action = 'run')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location $projectRoot
try {
    $python = Join-Path $projectRoot '.venv\Scripts\python.exe'
    $valid = $false
    if (Test-Path $python) {
        $version = & $python -c "import sys; assert sys.maxsize > 2**32; print('.'.join(map(str, sys.version_info[:2])))" 2>$null
        $valid = ($LASTEXITCODE -eq 0 -and $version -eq '3.12')
    }
    if (-not $valid) {
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if (-not $launcher) { throw 'Install Python 3.12 (64-bit) from python.org with the Python launcher enabled, then retry.' }
        & py -3.12 -c "import sys; assert sys.maxsize > 2**32" 2>$null
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 (64-bit) is required. Install it from python.org, then retry.' }
        if (Test-Path '.venv') {
            $backupName = '.venv-backup-' + [guid]::NewGuid().ToString('N')
            Move-Item '.venv' $backupName
            Write-Host "Previous environment preserved as $backupName"
        }
        & py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment.' }
    }
    $lockHash = & $python -c "import hashlib; from pathlib import Path; print(hashlib.sha256(Path('requirements-lock.txt').read_bytes()).hexdigest())"
    if ($LASTEXITCODE -ne 0) { throw 'Could not fingerprint requirements-lock.txt.' }
    $stamp = '.venv\requirements.sha256'
    $needsInstall = -not (Test-Path $stamp)
    if (-not $needsInstall) { $needsInstall = (Get-Content $stamp -Raw).Trim() -ne $lockHash }
    if (-not $needsInstall) {
        & $python -c "import pandas, sklearn, joblib, streamlit, openpyxl, torch, transformers, normalizer" 2>$null
        $needsInstall = $LASTEXITCODE -ne 0
    }
    if ($needsInstall) {
        # The authors' normalizer and its dependencies include source distributions.
        & $python -m pip install -r requirements-lock.txt
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check your connection and retry. No success stamp was written.' }
    }
    # Prefer CUDA on NVIDIA PCs; keep CPU-only setup working for CI and other PCs.
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & $python -c "import torch; assert torch.version.cuda is not None" 2>$null
        if ($LASTEXITCODE -ne 0) {
            & $python -m pip install -r requirements-gpu.txt
            if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed. Check your connection and retry.' }
        }
        & $python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable: check your NVIDIA driver'; print('GPU ready:', torch.cuda.get_device_name(0))"
        if ($LASTEXITCODE -ne 0) { throw 'NVIDIA GPU detected but PyTorch cannot use CUDA. Check your driver before training.' }
    }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependencies are inconsistent. Run setup_windows.bat after repairing or moving .venv.' }
    Set-Content -Path $stamp -Value $lockHash -Encoding ascii
    if ($Action -eq 'setup') { Write-Host 'Setup complete. Put BMHD.xlsx in data, then run run_demo_windows.bat.' }
    elseif ($Action -eq 'test') {
        & $python -m unittest discover -s tests -v
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $python -m py_compile app.py project.py bmhd/__init__.py bmhd/train.py bmhd/analyze.py bmhd/banglabert_model.py
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    else { & $python project.py $Action; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
} catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

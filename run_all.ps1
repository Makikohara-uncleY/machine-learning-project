param(
    [Parameter(Mandatory = $true)]
    [string]$Python,
    [int]$Epochs = 25
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Path ".mplcache" -Force | Out-Null
$env:MPLCONFIGDIR = (Resolve-Path ".mplcache").Path

& $Python -c "import sys, torch; print(sys.executable); print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
& $Python src\train_baselines.py --epochs $Epochs --runs 5
& $Python src\make_report.py

Write-Host "Done. Metrics: results\metrics_summary.csv"
Write-Host "Report source: report\report.tex"

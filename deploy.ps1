[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FilePath failed with exit code $LASTEXITCODE."
    }
}

function Resolve-Executable {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string[]]$FallbackPaths
    )

    $command = Get-Command $Name -ErrorAction SilentlyContinue
    if ($command) {
        return $command.Source
    }
    foreach ($candidate in $FallbackPaths) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }
    throw "$Name was not found. Install it or add it to PATH."
}

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$git = Resolve-Executable -Name "git.exe" -FallbackPaths @(
    (Join-Path $env:ProgramFiles "Git\cmd\git.exe"),
    (Join-Path ${env:ProgramFiles(x86)} "Git\cmd\git.exe")
)
$ssh = Resolve-Executable -Name "ssh.exe" -FallbackPaths @(
    (Join-Path $env:SystemRoot "System32\OpenSSH\ssh.exe")
)
$icacls = Join-Path $env:SystemRoot "System32\icacls.exe"
$sshDirectory = Join-Path $HOME ".ssh"
$downloadKey = Join-Path $HOME "Downloads\LightsailDefaultKey-ap-northeast-2.pem"
$alternateKey = Join-Path $HOME "ssh\lightsail-seoul.pem"
$keyPath = Join-Path $sshDirectory "lightsail-seoul.pem"

Set-Location $repoRoot

if (-not (Test-Path -LiteralPath $sshDirectory)) {
    New-Item -ItemType Directory -Path $sshDirectory | Out-Null
}

if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
    $availableKeys = @(
        @($downloadKey, $alternateKey) |
            Where-Object { Test-Path -LiteralPath $_ -PathType Leaf }
    )
    if ($availableKeys.Count -gt 1) {
        throw "Multiple candidate key files exist. Keep one and remove the ambiguity before deploying."
    }
    if ($availableKeys.Count -eq 1) {
        Move-Item -LiteralPath $availableKeys[0] -Destination $keyPath
    }
}
if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
    throw "Lightsail key not found. Place it at $keyPath, $downloadKey, or $alternateKey; do not upload it to GitHub."
}

Invoke-CheckedCommand -FilePath $icacls -Arguments @($keyPath, "/inheritance:r")
$identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
Invoke-CheckedCommand -FilePath $icacls -Arguments @($keyPath, "/grant:r", "${identity}:(R)")

$remoteUrl = (& $git remote get-url origin).Trim()
if ($LASTEXITCODE -ne 0 -or $remoteUrl -notmatch '(^|[:/])minho1396-lab/Stock-playground(?:\.git)?$') {
    throw "The origin remote is not the expected Stock-playground repository."
}
$branch = (& $git branch --show-current).Trim()
if ($LASTEXITCODE -ne 0 -or $branch -ne "main") {
    throw "Deployment must run from the main branch."
}
& $git diff --cached --quiet
if ($LASTEXITCODE -eq 0) {
    $hasStagedChanges = $false
} elseif ($LASTEXITCODE -eq 1) {
    $hasStagedChanges = $true
} else {
    throw "Unable to inspect staged Git changes."
}
if ($hasStagedChanges) {
    throw "Staged changes already exist. Unstage or commit them before deploying."
}

$trackedFiles = @(& $git ls-files)
if ($LASTEXITCODE -ne 0) {
    throw "Unable to inspect tracked files."
}
$trackedSecrets = @($trackedFiles | Where-Object { $_ -match '(^|/)\.env$|(?i)\.pem$' })
if ($trackedSecrets.Count -gt 0) {
    throw "Refusing to deploy: secret-like files are already tracked: $($trackedSecrets -join ', ')"
}
foreach ($ignoredPath in @(".env", "lightsail-seoul.pem")) {
    & $git check-ignore --quiet -- $ignoredPath
    if ($LASTEXITCODE -ne 0) {
        throw ".gitignore must exclude $ignoredPath before deploying."
    }
}

Invoke-CheckedCommand -FilePath $git -Arguments @("add", "-A")
$stagedFiles = @(& $git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) {
    throw "Unable to inspect staged files."
}
$stagedSecrets = @($stagedFiles | Where-Object { $_ -match '(^|/)\.env$|(?i)\.pem$' })
if ($stagedSecrets.Count -gt 0) {
    throw "Refusing to commit secret-like files: $($stagedSecrets -join ', ')"
}

& $git diff --cached --quiet
if ($LASTEXITCODE -eq 1) {
    Invoke-CheckedCommand -FilePath $git -Arguments @(
        "commit",
        "-m",
        "Update Stock-playground",
        "-m",
        "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
    )
} elseif ($LASTEXITCODE -ne 0) {
    throw "Unable to inspect staged Git changes."
}
Invoke-CheckedCommand -FilePath $git -Arguments @("push", "origin", "main")

$remoteScript = @'
set -euo pipefail
cd "$HOME/Stock-playground"
git pull --ff-only
source .venv/bin/activate
pip install -r requirements.txt

cron_tmp=$(mktemp)
trap 'rm -f "$cron_tmp"' EXIT
crontab -l 2>/dev/null | awk '
    $0 == "# BEGIN MINHO_UPBIT_PAPER_BOT" { skip = 1; next }
    $0 == "# END MINHO_UPBIT_PAPER_BOT" { skip = 0; next }
    !skip && $0 !~ /train_quant_ai\.py|run_paper_bot\.py|run_upbit_bot\.py|run_us_paper_bot\.py|morning_briefing\.py|telegram_fill_notifier\.py/ { print }
' > "$cron_tmp" || true
{
    cat "$cron_tmp"
    printf '%s\n' \
        "# BEGIN MINHO_UPBIT_PAPER_BOT" \
        "CRON_TZ=Asia/Seoul" \
        "15 22,23 * * 1-5 cd $HOME/Stock-playground && flock -n data/us-session.lock timeout -k 15 420 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python run_us_paper_bot.py --prepare >> us-session.log 2>&1" \
        "* 0-5,22-23 * * * cd $HOME/Stock-playground && flock -n data/us-session.lock timeout -k 15 180 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python paper_cycle.py tick US >> us-session.log 2>&1" \
        "10 8,16 * * 1-5 cd $HOME/Stock-playground && flock -n data/kr-session.lock timeout -k 15 300 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python run_paper_bot.py >> kr-session.log 2>&1" \
        "* 9-15 * * 1-5 cd $HOME/Stock-playground && flock -n data/kr-session.lock timeout -k 15 180 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python paper_cycle.py tick KRX >> kr-session.log 2>&1" \
        "5 9 * * * cd $HOME/Stock-playground && flock -n data/coin-monitor.lock timeout -k 15 240 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python run_upbit_bot.py >> coin-scan.log 2>&1" \
        "* * * * * cd $HOME/Stock-playground && flock -n data/coin-monitor.lock timeout -k 15 180 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python paper_cycle.py tick UPBIT >> coin-monitor.log 2>&1" \
        "30 7 * * 2-6 cd $HOME/Stock-playground && flock -n data/review-US.lock timeout -k 15 300 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python paper_cycle.py review US >> review-US.log 2>&1" \
        "35 16 * * 1-5 cd $HOME/Stock-playground && flock -n data/review-KRX.lock timeout -k 15 300 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python paper_cycle.py review KRX >> review-KRX.log 2>&1" \
        "30 9 * * * cd $HOME/Stock-playground && flock -n data/review-UPBIT.lock timeout -k 15 300 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python paper_cycle.py review UPBIT >> review-UPBIT.log 2>&1" \
        "0 10 * * 0 cd $HOME/Stock-playground && flock -n data/arena.lock timeout -k 30 1800 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python paper_cycle.py train UPBIT >> arena.log 2>&1" \
        "0 11 * * 0 cd $HOME/Stock-playground && flock -n data/arena.lock timeout -k 30 1800 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python paper_cycle.py train KRX >> arena.log 2>&1" \
        "0 12 * * 0 cd $HOME/Stock-playground && flock -n data/arena.lock timeout -k 30 1800 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python paper_cycle.py train US >> arena.log 2>&1" \
        "55 7 * * 2-6 cd $HOME/Stock-playground && flock -n data/arena.lock timeout -k 30 1800 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python paper_cycle.py experiment US >> arena.log 2>&1" \
        "50 9 * * * cd $HOME/Stock-playground && flock -n data/arena.lock timeout -k 30 1800 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python paper_cycle.py experiment UPBIT >> arena.log 2>&1" \
        "55 16 * * 1-5 cd $HOME/Stock-playground && flock -n data/arena.lock timeout -k 30 1800 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python paper_cycle.py experiment KRX >> arena.log 2>&1" \
        "0 6 * * * cd $HOME/Stock-playground && flock -n data/morning-briefing.lock timeout -k 20 240 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python morning_briefing.py --send >> morning-briefing.log 2>&1" \
        "0 9 * * * cd $HOME/Stock-playground && flock -n data/home-snapshot.lock timeout -k 15 90 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python telegram_fill_notifier.py --send-home-snapshot >> home-snapshot.log 2>&1" \
        "# END MINHO_UPBIT_PAPER_BOT"
} | crontab -
echo "Daily swing and US paper session jobs registered"
if systemctl cat minho-upbit-scalper.service >/dev/null 2>&1; then
    sudo systemctl disable --now minho-upbit-scalper.service
fi
if systemctl cat minho-api.service >/dev/null 2>&1; then
    sudo systemctl disable --now minho-api.service
fi
sudo systemctl restart minho-playground
for attempt in $(seq 1 30); do
    if curl --fail --silent --show-error --max-time 2 http://127.0.0.1:8501/_stcore/health; then
        echo
        echo "Minho Playground systemd service is healthy on port 8501."
        exit 0
    fi
    if ! sudo systemctl is-active --quiet minho-playground; then
        break
    fi
    sleep 1
done
echo "Minho Playground systemd service failed its health check." >&2
sudo systemctl status minho-playground --no-pager >&2 || true
exit 1
'@

$remoteScript = $remoteScript.Replace("`r`n", "`n")
$remoteScript | & $ssh -T `
    -o "StrictHostKeyChecking=accept-new" `
    -o "BatchMode=yes" `
    -i $keyPath `
    "ubuntu@52.79.142.80" "tr -d '\r' | bash -s"
if ($LASTEXITCODE -ne 0) {
    throw "Lightsail deployment failed with exit code $LASTEXITCODE."
}

Write-Output "Deployment complete: https://minho-aws.tail7936b4.ts.net/"

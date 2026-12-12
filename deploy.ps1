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

app_pattern='[s]treamlit run app.py --server.port 8501 --server.address 0.0.0.0'
for pid in $(pgrep -f "$app_pattern" || true); do
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline")"
    case "$cmdline" in
        *"streamlit run app.py --server.port 8501 --server.address 0.0.0.0"*)
            kill -TERM "$pid"
            ;;
    esac
done

for attempt in $(seq 1 20); do
    if ! pgrep -f "$app_pattern" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done
if pgrep -f "$app_pattern" >/dev/null 2>&1; then
    echo "The existing Streamlit process did not stop cleanly." >&2
    exit 1
fi
if ss -ltnH 'sport = :8501' | grep -q .; then
    echo "Port 8501 is occupied by a process not managed by this deployment." >&2
    exit 1
fi

nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 > app.log 2>&1 < /dev/null &
echo "$!" > .streamlit.pid
for attempt in $(seq 1 30); do
    if curl --fail --silent --show-error --max-time 2 http://127.0.0.1:8501/_stcore/health; then
        echo
        echo "Streamlit is healthy on port 8501."
        exit 0
    fi
    if ! kill -0 "$(cat .streamlit.pid)" 2>/dev/null; then
        break
    fi
    sleep 1
done
echo "Streamlit failed to become healthy; recent app.log output follows." >&2
tail -n 80 app.log >&2
exit 1
'@

$remoteScript = $remoteScript.Replace("`r`n", "`n")
$remoteScript | & $ssh -T `
    -o "StrictHostKeyChecking=accept-new" `
    -o "BatchMode=yes" `
    -i $keyPath `
    "ubuntu@52.79.147.36" "bash -s"
if ($LASTEXITCODE -ne 0) {
    throw "Lightsail deployment failed with exit code $LASTEXITCODE."
}

Write-Output "Deployment complete: http://52.79.147.36:8501"

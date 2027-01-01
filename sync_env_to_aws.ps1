[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$envPath = Join-Path $repoRoot ".env"
$keyPath = Join-Path (Join-Path $HOME ".ssh") "lightsail-seoul.pem"
$scp = Join-Path $env:SystemRoot "System32\OpenSSH\scp.exe"
$ssh = Join-Path $env:SystemRoot "System32\OpenSSH\ssh.exe"

if (-not (Test-Path -LiteralPath $envPath -PathType Leaf)) {
    throw ".env 파일이 없습니다: $envPath"
}
if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
    throw "Lightsail SSH 키가 없습니다: $keyPath"
}

# If GEMINI_API_KEY is filled in local .env, ensure AI_ENABLED=true automatically
$lines = Get-Content -LiteralPath $envPath -Encoding UTF8
$hasGeminiKey = $false
foreach ($line in $lines) {
    if ($line -match '^\s*GEMINI_API_KEY\s*=\s*(.+)$') {
        $val = $Matches[1].Trim().Trim('"').Trim("'")
        if ($val -and $val -notmatch 'YOUR_|여기에') {
            $hasGeminiKey = $true
        }
    }
}
if ($hasGeminiKey) {
    $updated = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^\s*AI_ENABLED\s*=') {
            $lines[$i] = "AI_ENABLED=true"
            $updated = $true
        }
    }
    if (-not $updated) {
        $lines += "AI_ENABLED=true"
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllLines($envPath, $lines, $utf8NoBom)
    Write-Output "[OK] GEMINI_API_KEY 감지 -> AI_ENABLED=true 자동 활성화 (UTF-8 BOM 제거)"
}

Write-Output "암호화 SSH(SCP)로 AWS Lightsail에 .env 안전 전송 중 (GitHub 미경유)..."
& $scp -o "StrictHostKeyChecking=accept-new" -o "BatchMode=yes" -i $keyPath $envPath "ubuntu@52.79.142.80:~/Stock-playground/.env"
if ($LASTEXITCODE -ne 0) {
    throw "SCP 전송 실패 (exit $LASTEXITCODE)"
}

$remoteCmd = @'
set -euo pipefail
sed -i '1s/^\xEF\xBB\xBF//' "$HOME/Stock-playground/.env"
chmod 600 "$HOME/Stock-playground/.env"
sudo systemctl restart minho-playground
if systemctl cat minho-upbit-scalper.service >/dev/null 2>&1; then
    sudo systemctl disable --now minho-upbit-scalper.service
fi
if systemctl cat minho-api.service >/dev/null 2>&1; then
    sudo systemctl disable --now minho-api.service
fi
if systemctl is-active --quiet minho-telegram-notifier.service; then
    sudo systemctl restart minho-telegram-notifier.service
fi
for attempt in $(seq 1 20); do
    if curl --fail --silent --max-time 2 http://127.0.0.1:8501/_stcore/health > /dev/null; then
        break
    fi
    sleep 1
done
cd "$HOME/Stock-playground"
.venv/bin/python - <<'PY'
import os
from dotenv import load_dotenv
load_dotenv(".env", override=True)
from ai_decider import is_ai_enabled
from broker_adapters import KISBrokerAdapter, KiwoomBrokerAdapter, UpbitBrokerAdapter
gemini_ok = bool(os.getenv("GEMINI_API_KEY", "").strip())
kw = KiwoomBrokerAdapter()
print("=== AWS 연결 상태 요약 ===")
print("Gemini AI 봇 필터:", "가동 중" if (is_ai_enabled() and gemini_ok) else ("키 연결됨(OFF)" if gemini_ok else "키 미설정"))
print("업비트 Open API :", "키 연결됨" if UpbitBrokerAdapter().is_configured else "키 미설정")
print("키움증권 REST API:", f"키 연결됨 ({'모의투자' if kw.is_paper else '실전'})" if kw.is_configured else "키 미설정")
if KISBrokerAdapter().is_configured:
    print("한국투자증권(KIS): 키 연결됨 (보조)")
PY

'@
$remoteCmd = $remoteCmd.Replace("`r`n", "`n")
$remoteCmd | & $ssh -T -o "StrictHostKeyChecking=accept-new" -o "BatchMode=yes" -i $keyPath "ubuntu@52.79.142.80" "tr -d '\r' | bash -s"
if ($LASTEXITCODE -ne 0) {
    throw "AWS 재시작/점검 실패 (exit $LASTEXITCODE)"
}

Write-Output "완료! http://52.79.142.80:8501 를 새로고침(F5)하세요."

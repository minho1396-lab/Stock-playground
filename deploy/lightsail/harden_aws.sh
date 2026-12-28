#!/usr/bin/env bash
# MinhoView AWS Lightsail OS Security Hardening Script
# Run on ubuntu@52.79.142.80 ONLY when explicitly approved by the owner.
#
# Configures:
#   1. UFW OS-level firewall (default deny incoming; allow 22, 80, 443; 8501 only via Tailscale)
#   2. fail2ban automatic SSH brute-force IP banning (5 fails -> 1h ban)
#   3. Strict 600/700 file permissions on .env and data/ ledgers
#   4. systemd NoNewPrivileges=true & PrivateTmp=true on minho-playground.service

set -euo pipefail

APP_DIR="$HOME/Stock-playground"

echo "[1/4] Tightening file permissions on .env and data/..."
if [ -f "$APP_DIR/.env" ]; then
    chmod 600 "$APP_DIR/.env"
fi
if [ -d "$APP_DIR/data" ]; then
    chmod 700 "$APP_DIR/data"
    find "$APP_DIR/data" -maxdepth 1 -type f \( -name "*.json" -o -name "*.jsonl" \) -exec chmod 600 {} +
fi

echo "[2/4] Enabling UFW firewall (allowing SSH 22, HTTP 80, HTTPS 443, Streamlit 8501)..."
if ! command -v ufw >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq ufw
fi
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow 22/tcp comment 'SSH'
sudo ufw allow 80/tcp comment 'HTTP'
sudo ufw allow 443/tcp comment 'HTTPS'
sudo ufw allow in on tailscale0 to any port 8501 proto tcp comment 'Streamlit via Tailscale only'
sudo ufw --force enable
sudo ufw status verbose

echo "[3/4] Installing and enabling fail2ban for SSH brute-force protection..."
if ! command -v fail2ban-client >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq fail2ban
fi
sudo tee /etc/fail2ban/jail.d/minho-sshd.local >/dev/null <<'EOF'
[sshd]
enabled = true
port = ssh
backend = systemd
maxretry = 5
findtime = 10m
bantime = 1h
EOF
sudo systemctl enable fail2ban
sudo systemctl restart fail2ban
sudo fail2ban-client status sshd || true

echo "[4/4] Hardening minho-playground.service with NoNewPrivileges & PrivateTmp..."
sudo mkdir -p /etc/systemd/system/minho-playground.service.d
sudo tee /etc/systemd/system/minho-playground.service.d/hardening.conf >/dev/null <<'EOF'
[Service]
NoNewPrivileges=true
PrivateTmp=true
ProtectControlGroups=true
ProtectKernelTunables=true
EOF
sudo systemctl daemon-reload
sudo systemctl restart minho-playground

echo "AWS Lightsail OS security hardening complete."

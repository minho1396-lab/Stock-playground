# AWS Lightsail deployment

This deploys the Streamlit dashboard behind Nginx Basic Auth and HTTPS. The
TradingView webhook is exposed only at `/webhook/tradingview`; it is not covered
by browser login and must use a unique `WEBHOOK_SECRET`. Live orders remain
disabled by the application.

## 1. Prepare Lightsail and DNS

1. Create an Ubuntu 24.04 instance and attach a Lightsail static IP.
2. In the Lightsail firewall, allow TCP 80 and 443. Allow SSH (22) only from
   your current public IP. Do not open ports 8000 or 8501.
3. Configure your domain's A record to the static IP and wait until DNS resolves.
   Let's Encrypt cannot issue a browser-trusted certificate for a bare IP.

## 2. Upload the source

From PowerShell in the project directory, create an archive without local
credentials or virtual environments:

```powershell
tar.exe -czf ..\minho-playground.tar.gz --exclude=.env --exclude=.venv --exclude=.venv-openapi32 --exclude=.pytest_cache --exclude=__pycache__ --exclude=.git .
scp ..\minho-playground.tar.gz ubuntu@YOUR_STATIC_IP:/tmp/
```

Connect over SSH and install the runtime:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip nginx apache2-utils certbot
sudo adduser --system --group --home /opt/minho-playground minho
sudo install -d -o minho -g minho /opt/minho-playground
sudo -u minho tar -xzf /tmp/minho-playground.tar.gz -C /opt/minho-playground
cd /opt/minho-playground
sudo -u minho python3 -m venv .venv
sudo -u minho .venv/bin/pip install -r requirements.txt
sudo -u minho cp .env.example .env
sudo chown minho:minho .env
sudo chmod 600 .env
sudo -u minho nano .env
```

Set KRX credentials and a newly generated webhook secret in `.env`. Generate a
secret on the server with `openssl rand -hex 32`; do not paste it into source
control, chat, or a TradingView alert shared with others. Keep
`LIVE_TRADING=false` and `AI_ENABLED=false`. The Kiwoom adapter is not verified
for live orders. Rotate any credentials that were previously stored in an
example file or shared outside the server.

## 3. Start the private application services

Both services bind only to loopback; clients must go through Nginx.

```bash
sudo cp deploy/lightsail/systemd/minho-streamlit.service /etc/systemd/system/
sudo cp deploy/lightsail/systemd/minho-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now minho-streamlit minho-api
sudo systemctl status minho-streamlit minho-api
```

Create a separate Basic Auth login for the dashboard. The password is prompted
interactively and is not stored in the repository:

```bash
sudo htpasswd -c /etc/nginx/minho.htpasswd minho
sudo chown root:www-data /etc/nginx/minho.htpasswd
sudo chmod 640 /etc/nginx/minho.htpasswd
sudo install -d -o www-data -g www-data /var/www/certbot
```

## 4. Obtain HTTPS and enable the site

Replace `YOUR_DOMAIN` in the Nginx configuration with the DNS name that points
to the Lightsail static IP. First enable the bootstrap configuration; it serves
only the certificate challenge and does not expose the app over plaintext HTTP:

```bash
sudo cp deploy/lightsail/nginx/minho-playground-bootstrap.conf /etc/nginx/sites-available/minho-playground
sudo nano /etc/nginx/sites-available/minho-playground
sudo ln -s /etc/nginx/sites-available/minho-playground /etc/nginx/sites-enabled/minho-playground
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl reload nginx
sudo certbot certonly --webroot -w /var/www/certbot -d YOUR_DOMAIN --email YOUR_EMAIL --agree-tos --no-eff-email
```

After Certbot succeeds, replace the bootstrap site with the HTTPS configuration,
edit its `YOUR_DOMAIN` values, then validate and reload Nginx:

```bash
sudo cp deploy/lightsail/nginx/minho-playground-https.conf /etc/nginx/sites-available/minho-playground
sudo nano /etc/nginx/sites-available/minho-playground
sudo nginx -t
sudo systemctl reload nginx
sudo certbot renew --dry-run
```

Visit `https://YOUR_DOMAIN`. The dashboard should request the Nginx Basic Auth
login. The webhook URL for TradingView is
`https://YOUR_DOMAIN/webhook/tradingview`; send the matching `WEBHOOK_SECRET`
in the JSON body along with `action` (`BUY` or `SELL`) and `symbol`. Do not
enable live trading: the current endpoint is a dry-run webhook only.

For service diagnostics, use `sudo journalctl -u minho-streamlit -u minho-api
-n 100 --no-pager`. Never put `.env`, Basic Auth passwords, or certificate
private keys in the uploaded archive or source control.

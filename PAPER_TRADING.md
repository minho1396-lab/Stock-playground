# MinhoBot Paper Trading

MinhoBot simulates trades only; it does not submit orders to a brokerage account.
The account starts with KRW 10,000,000 and begins recording from 2026-01-01.
Daily account state is stored in `data/minhobot_paper.json`, which is ignored by
Git so deployment pulls do not overwrite the server's paper-trading history.

## Run a daily update

Set `KIWOOM_APP_KEY` and `KIWOOM_APP_SECRET` in the server environment. Keep `LIVE_TRADING=false`. `KIWOOM_IS_PAPER` selects the quote host matching the issued key. The local paper order path never submits a broker order. KR/US use Kiwoom quote endpoints. Crypto uses Upbit public market data. Then run:

```powershell
.\.venv\Scripts\python.exe .\run_paper_bot.py
```

For Lightsail, schedule the following command after the Korean market close on
weekdays. Configure the cron timezone as `Asia/Seoul` on the server:

```cron
0 16 * * 1-5 cd /home/ubuntu/Stock-playground && /home/ubuntu/Stock-playground/.venv/bin/python run_paper_bot.py >> /home/ubuntu/Stock-playground/paper_bot.log 2>&1
```

The update is idempotent for each trading date. It checks held positions using
daily OHLC data, applies stop-loss/target exits before new entries, then saves
the account snapshot. The Streamlit MinhoBot tab also provides manual update
and confirmed reset controls.

## Upbit paper bot

The Upbit bot uses public KRW-market and daily-candle data; no Upbit API keys
are required. The account is persisted separately at
`data/upbit_paper.json`. Add the following to the Lightsail user's crontab to
run it at 09:05 Korea time on every day:

```cron
CRON_TZ=Asia/Seoul
5 9 * * * cd /home/ubuntu/Stock-playground && /home/ubuntu/Stock-playground/.venv/bin/python run_upbit_bot.py >> /home/ubuntu/Stock-playground/upbit_bot.log 2>&1
```

The bot evaluates only completed Upbit daily candles and records one update per
candle date. It scans the top 30 KRW markets by 24-hour traded value.

"""Offline checks. Isolated state and a synthetic password only."""
import secrets
from datetime import datetime
import sqlite3
from contextlib import closing

import pytest
from starlette.testclient import TestClient
from starlette.responses import HTMLResponse
from starlette.websockets import WebSocketDisconnect

import dashboard_sessions as auth
import security_guard as guard
import kiwoom_market as k

ORIGIN="https://dashboard.test"


async def page(scope,receive,send):
    if scope["type"]=="websocket":
        await receive()
        await send({"type":"websocket.accept"})
        while (await receive())["type"]!="websocket.disconnect":
            await send({"type":"websocket.send","text":"ok"})
        return
    headers=dict(scope["headers"])
    assert auth.HEADER.encode() in headers and auth.COOKIE.encode() not in headers.get(b"cookie",b"")
    await HTMLResponse('<h1>private</h1><form method="post" action="/_auth/logout"><button>logout</button></form>')(scope,receive,send)


@pytest.fixture
def demo(tmp_path,monkeypatch):
    state=dict(state_path=tmp_path/"locks.json")
    audit=dict(audit_path=tmp_path/"log.jsonl")
    monkeypatch.setattr(auth,"check_auth_lockout",lambda scope:guard.check_auth_lockout(scope,**state))
    monkeypatch.setattr(auth,"record_auth_failure",lambda scope:guard.record_auth_failure(scope,**state,**audit))
    monkeypatch.setattr(auth,"reset_auth_failures",lambda scope:guard.reset_auth_failures(scope,**state))
    monkeypatch.setattr(auth,"append_security_event",lambda *a:None)
    return auth.Dashboard(page,"dashboard.test",auth.Sessions(tmp_path/"db"),secrets.token_urlsafe(24))


def client_for(app,peer="127.0.0.1"):
    return TestClient(app,base_url=ORIGIN,client=(peer,3445),follow_redirects=False)


def login(c,demo):
    return c.post("/_auth/login",data={"password":demo.password},headers={"origin":ORIGIN})


def test_fixed_ttl_and_logout(demo):
    c=client_for(demo)
    assert 'type="password"' in c.get("/").text
    assert c.get("/_auth/status").status_code==401
    r=login(c,demo)
    assert r.status_code==303
    h=r.headers["set-cookie"].lower()
    assert all(x in h for x in ["__host-","secure","httponly","path=/","max-age=86400","samesite=strict"])
    assert "domain=" not in h and "private" in c.get("/").text
    with closing(sqlite3.connect(demo.store.path)) as db:
        expires=db.execute("SELECT expires FROM sessions").fetchone()[0]
        assert 86398<expires-auth.time.time()<=86400
        assert "set-cookie" not in c.get("/").headers
        assert db.execute("SELECT expires FROM sessions").fetchone()[0]==expires
        assert c.post("/_auth/logout",headers={"origin":ORIGIN}).status_code==303
        assert not db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    assert c.get("/_auth/status").status_code==401


def test_expiry(demo):
    c=client_for(demo)
    login(c,demo)
    with closing(sqlite3.connect(demo.store.path)) as db:
        db.execute("UPDATE sessions SET expires=0")
        db.commit()
        r=c.get("/")
        assert "Max-Age=0" in r.headers["set-cookie"]
        assert "private" not in r.text
        assert not db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]


def test_http_redirect_and_lockout(demo):
    assert login(client_for(demo,"100.64.1.1"),demo).headers["location"]==ORIGIN+"/"
    c=client_for(demo)
    assert c.post("/_auth/logout").status_code==403
    for i in range(5):
        assert c.post("/_auth/login",headers={"origin":ORIGIN},data={"password":"wrong"}).status_code==(401 if i<4 else 429)
    assert login(c,demo).status_code==429


def test_streamlit_websocket(demo):
    c=client_for(demo)
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("wss://dashboard.test/_stcore/stream",headers={"origin":ORIGIN}):
            pass
    login(c,demo)
    with c.websocket_connect("wss://dashboard.test/_stcore/stream",headers={"origin":ORIGIN}) as ws:
        ws.send_text("ping")
        assert ws.receive_text()=="ok"


def test_quote_clock():
    now=datetime(2026,12,29,10,14,30,tzinfo=k.NY)
    assert k.fresh_time("20261229","101420",now,"093000","160000",180)==now.timestamp()-10
    for d,t in [("20261228","101420"),("20261229","095945"),("20261229","101431")]:
        with pytest.raises(k.QuoteError):
            k.fresh_time(d,t,now,"093000","160000",90)


def test_upbit_daily(monkeypatch):
    from upbit_paper_trader import UpbitPublicAPI,closed_daily_candles
    q=UpbitPublicAPI()
    def rows(path,params):
        assert path=="candles/days"
        return [dict(market="KRW-BTC",candle_date_time_utc=f"2026-12-{day}T00:00:00",
                  candle_date_time_kst=f"2026-12-{day}T09:00:00",opening_price=3,high_price=4,
                  low_price=2,trade_price=3,candle_acc_trade_volume=5) for day in (29,28)]
    monkeypatch.setattr(q,"_get_json",rows)
    df=q.get_daily_ohlcv("KRW-BTC")
    assert len(closed_daily_candles(df,datetime(2026,12,29,10,tzinfo=k.KST)))==1
    with pytest.raises(ValueError):
        q.get_daily_ohlcv("KRW-ETH")


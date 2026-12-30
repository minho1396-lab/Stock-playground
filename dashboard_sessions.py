"""Fixed-lifetime, server-validated dashboard sessions. Only the browser holds the bearer."""
import asyncio
import hashlib
import hmac
import os
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import parse_qs

from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from security_guard import (append_security_event, check_auth_lockout, record_auth_failure,
                            reset_auth_failures)

COOKIE = "__Host-minho"
TTL = 86400
HEADER = "x-minho-session-id"
HEADERS = {"Cache-Control":"private, no-store","Referrer-Policy":"same-origin",
           "X-Content-Type-Options":"nosniff","X-Frame-Options":"DENY",
           "Content-Security-Policy":"default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'"}
LOGIN = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>민호뷰 · 로그인</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100svh;display:grid;place-items:center;
font:15px system-ui,sans-serif;background:radial-gradient(ellipse at top,#192338,#070910 69%);color:#f5f6fb}
main{width:min(400px,92vw);padding:34px 30px;border:1px solid #364154;border-radius:24px;
background:linear-gradient(145deg,#171f2d,#0e121e);box-shadow:0 26px 66px #0006}
b{font-size:13px;letter-spacing:3px;color:#ebca8b}h1{margin:24px 0;font-size:25px}
input,button{display:block;width:100%;padding:14px;border-radius:10px;font:inherit}
input{margin:8px 0 18px;background:#090d15;color:white;border:1px solid #48526a}
input:focus{outline:2px solid #edca8d}button{border:0;font-weight:700;color:#191608;
background:linear-gradient(#ffe8bb,#dbb477);cursor:pointer}small{display:block;margin-top:20px;
color:#bcc6d8;line-height:1.7}p{color:#ffbf9a;line-height:1.5}p:empty{display:none}
</style></head><body><main><b>MINHOVIEW</b><h1>대시보드 로그인</h1>
<form method="post" action="/_auth/login">
<label for="pw">접속 비밀번호</label>
<input id="pw" name="password" type="password" autocomplete="current-password" required maxlength="512">
<p role="alert">MESSAGE</p><button type="submit">로그인</button></form>
<small>이 기기에서 24시간 동안 로그인이 유지됩니다.<br>공용 기기에서는 사용 후 로그아웃해 주세요.</small>
</main></body></html>"""


class Sessions:
    def __init__(self,path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with closing(self.connect()) as db:
            db.execute("CREATE TABLE IF NOT EXISTS sessions (digest TEXT PRIMARY KEY, expires INTEGER NOT NULL)")
        if os.name=="posix":
            self.path.chmod(0o600)
        self.purge()

    def connect(self):
        return sqlite3.connect(self.path,timeout=4,isolation_level=None)

    def purge(self):
        with closing(self.connect()) as db:
            db.execute("DELETE FROM sessions WHERE expires<=?",(time.time(),))

    @staticmethod
    def digest(raw):
        return hashlib.sha256(raw.encode()).hexdigest()

    def issue(self):
        raw = secrets.token_urlsafe(32)
        self.purge()
        with closing(self.connect()) as db:
            db.execute("INSERT INTO sessions VALUES(?,?)",(self.digest(raw),int(time.time())+TTL))
        return raw

    def revoke(self,raw):
        if raw:
            with closing(self.connect()) as db:
                db.execute("DELETE FROM sessions WHERE digest=?",(self.digest(raw),))

    def valid(self,raw):
        if not raw or len(raw)!=43:
            return False
        with closing(self.connect()) as db:
            row = db.execute("SELECT expires FROM sessions WHERE digest=?",(self.digest(raw),)).fetchone()
        if row and row[0]>time.time():
            return True
        if row:
            self.revoke(raw)
        return False


def forget(response):
    response.delete_cookie(COOKIE,path="/",secure=True,httponly=True,samesite="strict")
    return response


class Dashboard:
    """ASGI wrapper for a single Streamlit app behind loopback Tailscale Serve."""
    def __init__(self,app,host,sessions,password):
        if not host or not password:
            raise RuntimeError("대시보드 도메인과 접속 비밀번호가 필요합니다.")
        self.app,self.host,self.store,self.password = app,host,sessions,password
        self.origin = "https://"+host

    async def auth(self,request,raw):
        if request.method!="POST" or request.headers.get("origin")!=self.origin:
            return Response(status_code=403,headers=HEADERS)
        if request.url.path=="/_auth/logout":
            self.store.revoke(raw)
            return forget(RedirectResponse("/",303,headers=HEADERS))
        if (request.url.path!="/_auth/login" or
                request.headers.get("content-type","").split(";")[0]!="application/x-www-form-urlencoded"):
            return Response(status_code=400,headers=HEADERS)
        data = bytearray()
        async for chunk in request.stream():
            if len(data)+len(chunk)>8192:
                return Response(status_code=413,headers=HEADERS)
            data.extend(chunk)
        form = parse_qs(data.decode("utf8",errors="replace"))
        pw = form.get("password",[""])[0].strip()
        locked,rem = check_auth_lockout("dashboard_login")
        if not locked:
            if hmac.compare_digest(pw.encode(),self.password.encode()):
                reset_auth_failures("dashboard_login")
                append_security_event("DASHBOARD_LOGIN_SUCCESS","대시보드 비밀번호 인증 성공")
                self.store.revoke(raw)
                response = RedirectResponse("/",303,headers=HEADERS)
                response.set_cookie(COOKIE,self.store.issue(),max_age=TTL,secure=True,
                                    httponly=True,samesite="strict",path="/")
                return response
            state = record_auth_failure("dashboard_login")
            locked,rem = state["locked"],state["remaining_sec"]
            msg = f"비밀번호가 일치하지 않습니다. ({state['fails']}/{state['max_attempts']})"
        if locked:
            msg = f"연속 로그인 실패로 잠금 상태입니다. {rem}초 후 다시 시도하세요."
        return HTMLResponse(LOGIN.replace("MESSAGE",msg),429 if locked else 401,headers=HEADERS)

    async def cleanup(self):
        while True:
            await asyncio.sleep(60)
            self.store.purge()

    async def __call__(self,scope,receive,send):
        kind = scope["type"]
        if kind=="lifespan":
            task=asyncio.create_task(self.cleanup())
            try:
                await self.app(scope,receive,send)
            finally:
                task.cancel()
            return
        conn = HTTPConnection(scope)
        local = scope["client"][0] in ("127.0.0.1","::1")
        secure = local and conn.headers.get("host")==self.host
        raw = conn.cookies.get(COOKIE,"") if secure else ""
        if kind=="websocket":
            if not secure or conn.headers.get("origin")!=self.origin or not self.store.valid(raw):
                return await send({"type":"websocket.close","code":1008})
        elif local and scope["path"]=="/_stcore/health":
            return await self.app(scope,receive,send)
        elif not secure:
            # Direct requests on the former HTTP port only redirect. Never trust proxy headers.
            response = RedirectResponse(self.origin+"/",303,headers=HEADERS)
            return await response(scope,receive,send)
        elif scope["path"] in {"/_auth/login","/_auth/logout"}:
            response = await self.auth(Request(scope,receive),raw)
            return await response(scope,receive,send)
        elif not self.store.valid(raw):
            if scope["path"]=="/" and scope["method"]=="GET":
                response=HTMLResponse(LOGIN.replace("MESSAGE",""),headers=HEADERS)
            else:
                response=Response(status_code=401,headers=HEADERS)
            if raw:
                forget(response)
            return await response(scope,receive,send)
        elif scope["path"]=="/_auth/status":
            return await Response(status_code=204,headers=HEADERS)(scope,receive,send)

        # No bearer token enters the Streamlit script. Keep only its non-reusable digest.
        headers = [(k,v) for k,v in scope["headers"] if k.lower() not in (HEADER.encode(),b"cookie")]
        cookies = "; ".join(c.strip() for c in conn.headers.get("cookie","").split(";")
                            if c.strip().partition("=")[0]!=COOKIE)
        if cookies:
            headers.append((b"cookie",cookies.encode("latin1")))
        headers.append((HEADER.encode(),self.store.digest(raw).encode()))
        inner = dict(scope,headers=headers,scheme="wss" if kind=="websocket" else "https")
        if kind=="http":
            async def protect(message):
                if message["type"]=="http.response.start" and scope["path"]=="/":
                    message["headers"]=[(k,v) for k,v in message["headers"] if k.lower()!=b"cache-control"]
                    message["headers"].append((b"cache-control",b"private, no-store"))
                await send(message)
            return await self.app(inner,receive,protect)

        async def guarded_receive():
            message = await receive()
            if message["type"]=="websocket.receive" and not self.store.valid(raw):
                return {"type":"websocket.disconnect","code":1008}
            return message

        runner = asyncio.create_task(self.app(inner,guarded_receive,send))
        try:
            while not runner.done():
                await asyncio.wait([runner],timeout=3)
                if not runner.done() and not self.store.valid(raw):
                    await send({"type":"websocket.close","code":1008})
                    return
            await runner
        finally:
            if not runner.done():
                runner.cancel()
                await asyncio.gather(runner,return_exceptions=True)


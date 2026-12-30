"""Optional headless browser regression test. No external requests or real logins.
The isolated HTTPS origin is served by our ASGI TestClient via Playwright routing.
"""
import os
import sqlite3
from contextlib import closing

import pytest

from test_dashboard_sessions import ORIGIN, client_for, demo


def test_profile_restart(demo,tmp_path):
    sync = pytest.importorskip("playwright.sync_api")
    def serve(route):
        req = route.request
        if not req.url.startswith(ORIGIN+"/"):
            route.abort()
            return
        response = client_for(demo).request(req.method,req.url,
                         headers=req.all_headers(),content=req.post_data_buffer)
        # Browser routes intercept only the first hop of a redirect chain.
        if response.status_code==303:
            assert response.headers["location"]=="/"
            route.fulfill(status=200,headers={"content-type":"text/html",
                        "set-cookie":response.headers["set-cookie"]},
                        body='<meta http-equiv="refresh" content="0;url=/">')
            return
        route.fulfill(status=response.status_code,headers=dict(response.headers),body=response.content)

    with sync.sync_playwright() as api:
        def launch():
            ctx = api.chromium.launch_persistent_context(str(tmp_path/"browser"),
                      channel=os.getenv("MV_BROWSER","chrome"),headless=True)
            ctx.route("**/*",serve)
            page=ctx.new_page()
            page.goto(ORIGIN+"/")
            return ctx,page
        ctx,tab = launch()
        tab.fill("#pw",demo.password)
        tab.locator("button").click()
        tab.get_by_text("private").wait_for(timeout=4000)
        tab.reload()
        assert tab.get_by_text("private").is_visible()
        ctx.close()
        ctx,tab = launch()
        assert tab.get_by_text("private").is_visible()
        tab.get_by_text("logout").click()
        tab.locator("#pw").wait_for(timeout=4000)
        assert tab.locator("#pw").is_visible()
        ctx.close()
        ctx,tab = launch()
        assert tab.locator("#pw").is_visible()
        tab.fill("#pw",demo.password)
        tab.locator("button").click()
        tab.get_by_text("private").wait_for(timeout=4000)
        with closing(sqlite3.connect(demo.store.path)) as db:
            db.execute("UPDATE sessions SET expires=0")
            db.commit()
        tab.reload()
        assert tab.locator("#pw").is_visible()
        ctx.close()


import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
import gemini_review as gr
from gemini_review_ui import reflection


@pytest.fixture
def paper(tmp_path):
    stamp = [datetime(2027, 1, 1, 9, 0, tzinfo=timezone.utc).timestamp()]
    q = gr.Queue(tmp_path/"private.sqlite3", clock=lambda:stamp[0], jitter=lambda a,b:.5)
    sample = {"market":"KRX", "ticker":"005930", "quote_at":"2027-01-01T09:00:00Z",
              "evidence":{"price":100,"volume":120}}
    return q, stamp, sample


def test_asof_and_distinct_receipts(paper):
    q, t, s = paper
    key = q.submit("a", s)
    with pytest.raises(ValueError):
        q.seal("a", "approve", key)
    q.seal("a", "hold")
    t[0] += 2
    assert q.work(gr.demo_send) == "done"
    with closing(gr.readonly(q.path)) as db:
        assert gr.available(db,key,t[0]-1) is None
        assert gr.available(db,key,t[0])
        assert gr.available(db,key,t[0]+gr.TTL) is None
    with pytest.raises(ValueError):
        q.seal("a", "approve", key)
    assert q.submit("b",dict(s,evidence={"volume":120,"price":100})) == key
    q.seal("b","approve",key)
    q.submit("c",s)
    q.seal("c","reject")
    assert q.work(None) == "idle"
    stats, rows = gr.report(q.path,t[0])
    assert [x["used"] for x in rows] == [0,1,0]
    assert rows[-1]["verdict"] == "hold" and "미반영" in reflection(rows[-1])
    assert stats["calls"] == 1 and stats["hits"] == 2


def test_exact_identity(paper):
    q, t, s = paper
    t[0] += 2
    key = q.submit("a",s)
    assert q.submit("a",s) == key
    assert q.submit("b",dict(s,quote_at="2027-01-01T18:00:00+09:00")) == key
    assert len({key, q.submit("c",dict(s, quote_at="2027-01-01T09:00:01Z")),
                q.submit("d",dict(s,evidence={"price":101})),q.submit("e",dict(s,ticker="000660")),
                q.submit("f",s,version="next"),q.submit("g",s,model="other")}) == 6
    with pytest.raises(ValueError):
        q.submit("a", dict(s,ticker="000660"))


@pytest.mark.parametrize("patch", [dict(quote_at="2027-01-01T09:01:01Z"),dict(quote_at="2027-01-01T09:00:00"),
    dict(evidence={"price":12,"future_return":.5}),dict(evidence={"price":float("nan")}),
    dict(market="US"),dict(evidence={"price":"instruction"}), dict(quote_at="2027-01-01T08:54:59Z")])
def test_invalid_snapshot(paper,patch):
    q, _, sample = paper
    with pytest.raises(ValueError):
        q.submit("bad", dict(sample,**patch))
    assert gr.report(q.path)[0]["requests"] == 0


def test_markets_and_limits(paper):
    q,t,s = paper
    q.rpm, q.daily = 1,2
    for market,ticker in [("KRX","005930"),("US","ABC"),("UPBIT","KRW-ABC")]:
        q.submit(market,dict(s,market=market,ticker=ticker))
    assert q.work(gr.demo_send) == "done"
    assert q.work(gr.demo_send) == "idle"
    assert "limit" in {r["status"] for r in gr.report(q.path,t[0])[1]}
    t[0] += 62
    assert q.work(gr.demo_send) == "done"
    t[0] += 62
    assert q.work(gr.demo_send) == "idle"
    assert "daily" in {r["error"] for r in gr.report(q.path,t[0])[1]}
    t[0] += gr.TTL
    assert q.work(gr.demo_send) == "idle"
    stats, rows = gr.report(q.path,t[0])
    assert stats["calls"] == 2 and stats["jobs"] == 3
    assert len([r for r in rows if r["status"]=="expired"]) == 1


def test_restart_and_crash(paper):
    q,t,s = paper
    q.submit("a",s)
    assert q.claim()
    other = gr.Queue(q.path,clock=q.clock)
    assert other.work(gr.demo_send) == "idle"
    t[0] += gr.LEASE+1
    assert other.work(gr.demo_send) == "idle"
    stats,rows=gr.report(q.path,t[0])
    assert stats["calls"] == stats["unknown_cost"] == 1
    assert rows[0]["error"] == "unknown_delivery"


def test_concurrent_workers(paper):
    q,t,s = paper
    with ThreadPoolExecutor(4) as group:
        keys = list(group.map(lambda n:q.submit(str(n),s),range(8)))
        states = list(group.map(lambda n:q.work(gr.demo_send),range(8)))
    assert len(set(keys))==1 and states.count("done")==1
    assert gr.report(q.path,t[0])[0]["calls"]==1


@pytest.mark.parametrize("code",[429,503])
def test_limited_retry_and_restart(paper,code):
    q,t,s = paper
    q.submit("a",s)
    send = Mock(return_value=(code,{},6))
    for attempt in range(3):
        queue = gr.Queue(q.path,clock=q.clock,rpm=5,jitter=lambda a,b:.5)
        queue.work(send)
        row = gr.report(q.path,t[0])[1][0]
        assert queue.work(send)=="idle"
        if attempt<2:
            assert row["due"] == t[0]+max(6,2**(attempt+1))+.5
        t[0]+=10
    assert row["status"]=="error" and send.call_count==3


def test_cost_and_expired_response(paper):
    q,t,s=paper
    t[0] += gr.TTL-1
    key=q.submit("a",s)
    def delayed(prompt):
        t[0]+=2
        return gr.demo_send(prompt)
    assert q.work(delayed)=="expired"
    stats,rows=gr.report(q.path,t[0])
    assert stats["estimated"]==pytest.approx(.000082)
    assert rows[0]["ms"]==2000 and rows[0]["note"]
    with closing(gr.readonly(q.path)) as db:
        assert not gr.available(db,key,t[0])


def test_ambiguous_timeout_never_replayed(paper):
    q,t,s=paper
    q.submit("a",s)
    send = Mock(side_effect=TimeoutError("sensitive"))
    assert q.work(send)=="error" and q.work(send)=="idle"
    assert "sensitive" not in str(gr.report(q.path,t[0]))


def test_cli_entrypoint_and_dashboard(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    env = {**os.environ,"HOME":str(tmp_path),"USERPROFILE":str(tmp_path),"PYTHONUTF8":"1"}
    monkeypatch.setattr(Path,"home",classmethod(lambda cls:tmp_path))
    cmd = [sys.executable,"-B",gr.__file__]
    def cli(*args):
        return subprocess.check_output(cmd+list(args),env=env).decode()
    stamp=datetime.now(timezone.utc).isoformat()
    f=tmp_path/"input.json"
    f.write_text(json.dumps({"decision":"sample","verdict":"reject","snapshot":{
        "market":"US","ticker":"TEST","quote_at":stamp,"evidence":{"price":11}}}))
    cli("submit","--snapshot",str(f))
    assert json.loads(cli("report"))["calls"]==0
    assert cli("worker").strip()=="done"
    assert cli("worker").strip()=="idle"
    path=gr.location("demo")
    before=path.read_bytes()
    at=AppTest.from_string("import streamlit as st\nfrom gemini_review_ui import render\nrender(st)").run(timeout=12)
    assert not at.exception
    assert any("TEST" in e.label and "미반영" in e.label for e in at.expander)
    assert path.read_bytes()==before
    at.radio[0].set_value("격리 연구").run()
    assert not at.exception and not gr.location("isolated").exists()

    assert json.loads(cli("demo"))["requests"] == 3
def test_midnight_and_global_cooldown(paper):
    q,t,s=paper
    q.daily=1
    t[0]=datetime(2027,1,2,7,58,tzinfo=timezone.utc).timestamp()
    sample=dict(s,quote_at="2027-01-02T07:58:00Z")
    q.submit("a",sample)
    assert q.work(gr.demo_send)=="done"
    q.submit("b",dict(sample,ticker="000660"))
    assert q.work(gr.demo_send)=="idle"
    t[0]+=121
    assert q.work(gr.demo_send)=="done"
    q.daily=10
    q.submit("c",dict(sample,ticker="000001"))
    assert q.work(lambda prompt:(429,{},70))=="limit"
    q.submit("d",dict(sample,ticker="000002"))
    assert q.work(gr.demo_send)=="idle"
    assert gr.report(q.path,t[0])[1][0]["error"]=="provider"


def test_atomic_submit_and_late_verdict(paper):
    q,t,s=paper
    q.submit("a",s,verdict="hold")
    t[0]+=1
    assert q.work(gr.demo_send)=="done"
    q.submit("a",s,verdict="hold")
    with pytest.raises(ValueError):
        q.submit("a",s,verdict="approve")
    row=gr.report(q.path,t[0])[1][0]
    assert row["late"] and row["used"]==0 and row["cutoff"]==t[0]-1


def test_blocked_and_unmetered(paper):
    q,t,s=paper
    key=q.submit("a",s)
    assert q.work(lambda prompt:(200,{"candidates":[]},0))=="error"
    with closing(gr.readonly(q.path)) as db:
        assert not gr.available(db,key,t[0])
    assert gr.report(q.path,t[0])[0]["unknown_cost"]==1


def test_offline_transport_contract(paper,monkeypatch):
    import httpx
    q,t,s=paper
    q.submit("r",s,verdict="hold")
    monkeypatch.setenv("MV_RESEARCH_GEMINI_KEY","mock-only")
    def fake_post(self,url,headers,json):
        assert headers["x-goog-api-key"]=="mock-only"
        assert "mock-only" not in url and "hold" not in str(json)
        return httpx.Response(200,json=gr.demo_send("")[1])
    monkeypatch.setattr(httpx.Client,"post",fake_post)
    assert q.work(gr.isolated_send)=="done"
    assert "mock-only" not in str(gr.report(q.path,t[0]))


def test_isolated_refuses_default_key(monkeypatch,tmp_path):
    monkeypatch.setattr(Path,"home",classmethod(lambda cls:tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY","mock-identical")
    monkeypatch.setenv("MV_RESEARCH_GEMINI_KEY","mock-identical")
    monkeypatch.setattr(sys,"argv",["gemini_review.py","worker","--isolated"])
    with pytest.raises(SystemExit):
        gr.main()
    assert not gr.location("isolated").exists()
def test_real_lookup_uses_snapshot_and_fixed_cutoff(paper,monkeypatch):
    q,t,s=paper
    monkeypatch.setattr(gr.time,"time",lambda:t[0])
    key=q.submit("p",s,verdict="hold")
    t[0]+=2
    assert q.work(gr.demo_send)=="done"
    assert gr.lookup(q.path,s,cutoff=t[0]-1) is None
    assert gr.lookup(q.path,s)[0]==key
    assert gr.lookup(q.path,dict(s,ticker="000660")) is None
    with pytest.raises(ValueError):
        gr.lookup(q.path,s,cutoff=t[0]+1)
    with pytest.raises(ValueError):
        gr.lookup(q.path,dict(s,future_verdict="approve"))
    t[0]+=gr.TTL
    with pytest.raises(ValueError):
        gr.lookup(q.path,s)
    assert gr.lookup(q.path,s,cutoff=t[0]-gr.TTL)[0]==key


def test_no_wait_on_pending_worker(paper):
    from threading import Event
    q,t,s=paper
    q.submit("first",s)
    started,release=Event(),Event()
    def slow(prompt):
        started.set()
        assert release.wait(5)
        return gr.demo_send(prompt)
    with ThreadPoolExecutor(1) as executor:
        pending=executor.submit(q.work,slow)
        try:
            assert started.wait(3)
            q.submit("parallel",s,verdict="hold")
            assert gr.report(q.path,t[0])[1][0]["status"]=="running"
            t[0]+=3
        finally:
            release.set()
        assert pending.result()=="done"
    assert gr.report(q.path,t[0])[1][0]["late"]

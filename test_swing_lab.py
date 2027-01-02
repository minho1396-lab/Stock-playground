"""Offline paper-path checks, no provider credentials or live account files."""
import asyncio
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import ai_decider as ai
import learning_arena as arena
import paper_trader as kr
import swing_lab as lab
import swing_review as review
import upbit_paper_trader as coin
import us_paper_trader as us


@pytest.fixture(autouse=True)
def isolated(tmp_path,monkeypatch):
    monkeypatch.setattr(lab,"LAB",tmp_path/"lab")
    monkeypatch.setenv("LIVE_TRADING","false")
    monkeypatch.setenv("TRADING_KILL_SWITCH","false")
    monkeypatch.setenv("GPT_SHADOW_LEDGER_PATH",str(tmp_path/"ledger.json"))
    monkeypatch.setenv("GPT_SHADOW_DAILY_LIMIT","100")
    monkeypatch.setenv("GPT_DAILY_BUDGET_USD","1")
    monkeypatch.setenv("OPENAI_API_KEY","offline")
    monkeypatch.setenv("GEMINI_API_KEY","")


def approve(**kw):
    v = dict(status="ok",approved=True,score=77)
    return ai.AIDecision(True,77,"ok","mock-astra",False,dict(gpt_primary=v,gpt_shadow=v))


def frame(n=140):
    p = np.arange(n)*.1+86
    return pd.DataFrame(dict(open=p-.1,high=p+1,low=p-1,close=p,volume=50000),
                        index=pd.bdate_range(end="2026-12-28",periods=n))


def test_regime_and_risk():
    a = us.new_account()
    assert lab.regime(frame())=="pullback"
    x = frame()
    x.iloc[-1,3]*=.8
    assert lab.regime(x)=="crash"
    def size(state):
        return lab.allowance(a,"US","20261229","X",100,90,2000,state)
    assert 0==size("crash")<size("weak")<size("range")<size("pullback")<1000
    a["cash"]*=.97
    assert not size("pullback")
    a["cash"]=a["initial_capital"]
    a["trade_logs"]=[dict(trade_date="20261229",ticker="X")]
    assert not size("range")


def test_price_age_depth_and_spread():
    q = dict(close=100,depth=3,timestamp=time.time())
    assert lab.quote_fill("US",q,"BUY",800)[1]==300
    for x in [dict(depth=0),dict(timestamp=time.time()-200),dict(spread=.01)]:
        assert lab.quote_fill("US",{**q,**x},"BUY",800)==(None,0)


@pytest.mark.parametrize("stale",[True,False])
def test_kr_next_session_approval(tmp_path,monkeypatch,stale):
    path=tmp_path/"kr.json"
    q = dict(close=10000,depth=20,timestamp=time.time())
    quotes = iter([q,None if stale else q])
    monkeypatch.setattr(kr,"_kr_quote",lambda t:next(quotes))
    df=pd.DataFrame([{"티커":"005930","현재가":9990,"추천손절(-2ATR)":9500,"1차익절(+3ATR)":11000,"외인(억)":3}])
    a=kr.update_account("20261229",df,None,path,ai_evaluator=approve,session={"signal_day":"20261228","regime":"pullback"})
    assert bool(a["holdings"]) is not stale
    if not stale:
        pos=a["holdings"]["005930"]
        assert pos["buy_date"]=="20261229" and pos["buy_price"]>10000 and pos["shares"]<=20
    with lab.db() as db:
        assert db.execute("select result from votes").fetchone()[0]==("no_fill" if stale else "approve")


def test_us_real_session_with_mocked_astra(tmp_path,monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls,tz=None):
            return datetime(2026,12,29,10,15,tzinfo=us.NY_TZ).astimezone(tz)
    monkeypatch.setattr(us,"datetime",Clock)
    now=Clock.now().timestamp()
    monkeypatch.setattr(time,"time",lambda:now)
    q=dict(open=100.,high=100.,low=100.,close=100.,timestamp=now,depth=7)
    monkeypatch.setattr(us,"_session_bar",lambda s:q)
    async def vote(*args,**kw):
        return dict(status="ok",approved=True,score=88,reason="ok",model="mock-astra")
    monkeypatch.setattr(ai,"_evaluate_openai_shadow",vote)
    df=pd.DataFrame([dict(ticker="MA",name="MA",current_price=100,stop_price=95,target_price=115,dollar_volume=5e9)])
    path=tmp_path/"us.json"
    a=us.update_account("20261229",df,{"MA":q},path,session=dict(regime="range",quotes_at=now),
                        daily_frames={"MA":frame()},broker_executor=lambda **k:pytest.fail("broker called"))
    assert 1<=a["holdings"]["MA"]["shares"]<=7 and a["holdings"]["MA"]["shares"]%1==0
    assert a["trade_logs"][0]["fill_price"]>100
    a=us.update_account("20261229",df,{"MA":q},path,session=dict(regime="range",quotes_at=now),force_rescan=True)
    assert len(a["history"])==len(a["trade_logs"])==1
    q.update(open=90,high=90,low=90,close=90)
    a=us.update_account("20261229",pd.DataFrame(),{"MA":q},path,session=dict(regime="range",quotes_at=now),force_rescan=True)
    assert not a["holdings"] and a["closed_trades"][0]["sell_price"]<90
    assert lab.readiness("US",a)["n"]==1


def test_coin_depth(tmp_path):
    class Fake:
        def _get_json(self,*args):
            return [dict(market="KRW-ETH",timestamp=int(time.time()*1000)-1,
                         orderbook_units=[dict(bid_price=9999,ask_price=10000,ask_size=40)])]
    df=pd.DataFrame([dict(ticker="KRW-ETH",current_price=10000,stop_price=9500,target_price=11500,turnover_24h=1e9)])
    a=coin.update_account("20261229",df,{},tmp_path/"coin.json",ai_evaluator=approve,quote_source=Fake(),regime="pullback")
    assert 0<a["holdings"]["KRW-ETH"]["shares"]<=10


def test_same_scenario_for_both_sides():
    df=frame().tail(4)
    df.iloc[0,2]=1
    df.iloc[1,1]=120
    df.iloc[1,2]=80
    v=dict(day=df.index[0].strftime("%Y%m%d"),market="KRX",action="BUY",stop=95,target=110)
    a=review.replay(dict(v,result="approve"),df,3)
    b=review.replay(dict(v,result="reject"),df,3)
    assert a[0]==b[0]<-4 and a[1]=="승인 손실" and b[1]=="회피 손실"
    assert review.replay(dict(v,result="reject"),df,5) is None


def test_unavailable_excluded():
    a=dict(ai_decisions=[dict(timestamp="2026-12-29T10:00:00+09:00",ticker="MA",action="BUY",approved=False,
                              gpt_shadow={"status":"error"},reason="failure",lab_day="20261229")])
    lab.archive("US",a)
    lab.archive("US",a)
    with lab.db() as db:
        assert [r[0] for r in db.execute("SELECT result FROM votes")]==["unavailable"]


def test_selection_and_reversion():
    item={"champion":{"version":"A"},"trial":{"version":"B"}}
    rows=[(i,3 if i%4!=0 else -2,{"A":True,"B":i%4!=0 or i%12==0}) for i in range(60)]
    review.select(item,rows[:59])
    assert item["champion"]["version"]=="A"
    review.select(item,rows)
    assert item["champion"]["version"]=="B"
    review.select(item,[(i,3 if i%4!=0 else -2,{"A":True,"B":i%4==0}) for i in range(120)])
    assert item["champion"]["version"]=="A"


def test_partial_exits_count_once():
    a=us.new_account()
    a["closed_trades"]=[dict(learning_id="MA",realized_pnl=p,gpt_shadow={"status":"ok","approved":True}) for p in (14,-8)]
    a["holdings"]={"MA":dict(learning_id="MA",current_price=100,shares=1)}
    assert lab.readiness("US",a)["n"]==0
    a["holdings"]={}
    r=lab.readiness("US",a)
    assert r["mean"]==6 and r["n"]==1 and not r["paper_criteria"]


def test_bad_json_still_accounts_for_usage(monkeypatch):
    class Client:
        def __init__(self,**kwargs):pass
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        async def post(self,*args,**kwargs):
            class Reply:
                status_code=200
                def json(self):
                    return dict(status="completed",output_text="{",usage=dict(input_tokens=1000,output_tokens=100))
            return Reply()
    monkeypatch.setattr(ai.httpx,"AsyncClient",Client)
    r=asyncio.run(ai._evaluate_openai_shadow("sample",caller_source="US_PAPER_BOT",enabled_override=True))
    assert r["status"]=="error"
    q=ai.get_gpt_quota_status()
    assert q["daily_cost_usd"]==pytest.approx(.012) and q["counts"]["US"]==1


def test_unpriced_kr_candidates_do_not_consume_review_slots(tmp_path,monkeypatch):
    valid="000007"
    quote=dict(close=10000,depth=20,timestamp=time.time())
    monkeypatch.setattr(kr,"_kr_quote",lambda t:quote if t==valid else None)
    candidates=pd.DataFrame([{"티커":str(i).zfill(6),"현재가":10000,"추천손절(-2ATR)":9500,
                              "1차익절(+3ATR)":11000,"외인(억)":3} for i in range(1,8)])
    book=kr.update_account("20261229",candidates,None,tmp_path/"kr.json",ai_evaluator=approve,
                           session={"signal_day":"20261228","regime":"pullback"})
    assert valid in book["holdings"]
    assert list(book["session"]["funnel"].values()).count("시세 미확인")==6


def test_experience_returns_balanced_historical_numeric_examples():
    with lab.db() as db:
        for i in range(28):
            day=f"202611{1+i:02d}"
            avail=f"202612{1+(i%20):02d}"
            action="approve" if i%2 else "reject"
            net=2 if i%4>=2 else -1
            vote=db.execute("""INSERT INTO votes (market,day,ticker,action,stamp,state,result,score,price,stop,target)
                            VALUES ('US',?,'MA','BUY',?,'range',?,70,100,95,111)""",(day,day,action)).lastrowid
            db.execute("INSERT INTO outcomes(vote,horizon,net,label,available_at) VALUES (?,5,?,'test',?)",(vote,net,avail))
    assert lab.experience("US","20261129","NVDA","range",100,95,111)=={}
    result=lab.experience("US","20261229","NVDA","range",100,95,111)
    assert len(result["groups"])==4
    assert sum(group["n"] for group in result["groups"].values())==28


def test_pytest_cannot_write_to_production_swing_lab_db(monkeypatch):
    # conftest.py isolates lab.LAB away from production data/swing_lab by default
    prod_lab = lab.DATA / "swing_lab"
    assert lab.LAB.resolve() != prod_lab.resolve()
    # Even if forced back to production path during pytest, lab.db() must refuse to write
    monkeypatch.setattr(lab, "LAB", prod_lab)
    with pytest.raises(RuntimeError, match="운영 swing_lab DB 쓰기 차단"):
        with lab.db():
            pass

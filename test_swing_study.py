"""Synthetic inputs only. Never load the production data directory."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import math

import pytest
from research_lab import swing_replay as sr
from research_lab import swing_validation as sv


def paper(market="UPBIT",size=112,symbols=1):
    start=datetime(2022,1,3,0 if market=="UPBIT" else 21 if market=="US" else 7,tzinfo=timezone.utc)
    days=[]
    for i in range(size*2):
        when=start+timedelta(days=i)
        if market=="UPBIT" or when.weekday()<5:
            days.append(when)
        if len(days)==size:
            break
    plan=dict(kind="synthetic",market=market,strategy="v1",calendar_version="fixture",
              asof=days[-1].isoformat(),closes=[d.isoformat() for d in days],
              boundaries=[days[int(size*p)].isoformat() for p in (.5,.65,.8,.99)],
              policy=dict(capital=1000,participation=.01,rates=[.0005,.001,.001],benchmark="fixture_index"),
              events=[],bars=[])
    for j in range(symbols):
        ticker={"UPBIT":"KRW-X","KRX":"00000","US":"S"}[market]+str(j)
        for i,day in enumerate(days):
            stamp=day.isoformat()
            p=100+math.sin((i+j)/2)*10
            plan["bars"].append(dict(market=market,ticker=ticker,at=stamp,known_at=stamp,tradable=True,
                                     raw=p,adjusted=p,benchmark=100+i/20,quality="ok",action="none",turnover=1e7))
            vote=dict(at=stamp,model="mock",standalone=True,prompt="r1",reply="mock",approved=i%2==0,used=True,cost_usd=.0001)
            event=dict(market=market,ticker=ticker,at=stamp,strategy="v1",version="frozen",regime="range",
                       snapshot_id=str(i)+"-"+str(j),features_at=stamp,probability=.65,
                       features={k:dict(at=stamp,known_at=stamp,value=math.cos(i*f+j),source="fixture")
                                 for f,k in enumerate(sr.FEATURES,1)},
                       votes={k:dict(vote) for k in sr.ARMS},
                       stages=[dict(stage=k,at=stamp,state="HOLD" if k=="final" and i%2 else "PASS",
                                    code="RISK" if k=="final" and i%2 else "OK") for k in sr.STAGES])
            plan["events"].append(event)
    return plan


@pytest.mark.parametrize("market",sr.HORIZONS)
def test_markets(market):
    data=paper(market)
    result=sv.evaluate(data)
    assert result["kind"]=="synthetic"
    assert len(result["decisions"])==112
    for key,h in result["horizons"].items():
        assert sum(h["counts"].values())==112
        assert h["cohorts"]["HOLD"]["n"] and h["cohorts"]["PASS"]["n"]
        assert h["proposal"]["local"]=="retain"
        assert h["folds"][-1]["period"]=="holdout"
        assert h["virtual"]["cost"]>0
    assert result["horizons"]["1"]["virtual"]["fills"]<=56
    json.dumps(result,allow_nan=False)


def test_outcome_and_corporate_actions():
    data=paper()
    def first():
        rows,closes,bars,asof=sr.load(data)
        return sr.label(rows[0],bars,closes,1,asof,data["policy"])
    outcome=first()
    assert outcome["start"]==1 and outcome["end"]==2
    data["bars"][2].update(action="adjusted",raw=1)
    assert first()["net"]==outcome["net"]
    for change,state in [({"tradable":False},"no_exit"),({"action":"unknown"},"corporate_or_quality"),
                         ({"turnover":0},"liquidity")]:
        saved=data["bars"][2].copy()
        data["bars"][2].update(change)
        assert first()["status"]==state
        data["bars"][2]=saved
    data["bars"][1]["tradable"]=False
    assert first()["status"]=="no_entry"
    data["bars"].pop(1)
    assert first()["status"]=="missing_entry"


def test_no_late_or_duplicate_use():
    data=paper()
    event=data["events"][0]
    gem=event["votes"]["gemini"]
    gem.update(used=False,at=data["closes"][2])
    row=sr.load(data)[0][0]
    assert row["votes"]["gemini"] is None
    assert row["record"]["votes"]["gemini"]["reply"]=="mock"
    gem["used"]=True
    with pytest.raises(ValueError):
        sr.load(data)
    gem["used"]=False
    event["features"][sr.FEATURES[0]]["known_at"]=data["closes"][1]
    with pytest.raises(ValueError):
        sr.load(data)
    event["features"]={}
    data["events"].append(deepcopy(event))
    with pytest.raises(ValueError):
        sr.load(data)


def test_stage_stop_and_profit_exclusions():
    data=paper()
    for i,status in enumerate(("ERROR","UNKNOWN","HOLD")):
        r=data["events"][i]
        r.update(votes={},stages=[dict(stage=sr.STAGES[0],at=r["at"],code="NO_BARS",state=status)],probability=None)
    result=sv.evaluate(data)
    assert result["horizons"]["1"]["counts"]["unverified"]==2
    assert result["coverage"]["local"]["absent"]==3
    assert result["reasons"][sr.STAGES[0]+"/NO_BARS"]==3


def test_mature_only_balanced_context():
    data=paper()
    rows,times,bars,asof=sr.load(data)
    history=sr.history(rows,times,bars,asof,data["policy"],1)
    query=history[75]
    context=sr.experience(history,query)
    assert context["eligible"] and len(context["sources"])<=12
    assert all(sr.timestamp(item["known"])<query["at"] for item in context["sources"])
    for field in ("market","version","regime","strategy","h"):
        assert not sr.experience(history,dict(query,**{field:"other"}))["eligible"]
    assert not sr.experience([r for r in history if r.get("net",0)>0],query)["eligible"]


def test_new_model_offline_and_frozen():
    data=paper(size=186,symbols=7)
    rows,times,bars,asof=sr.load(data)
    labels=sr.history(rows,times,bars,asof,data["policy"],1)
    cuts=list(map(sr.timestamp,data["boundaries"]))
    result=sv.validation(labels,times,cuts,1,data["policy"])
    last=result["folds"][-1]
    assert last["model"] and last["views"]["local"]["trial_brier"] is not None
    assert sr.timestamp(last["model"]["most_recent_label"])<cuts[2]-timedelta(days=1)
    for r in labels:
        if r["at"]>=cuts[2] and r["status"]=="mature":
            r["net"]+=.1
    again=sv.validation(labels,times,cuts,1,data["policy"])["folds"][-1]
    assert again["model"]==last["model"] and again["contexts"]==last["contexts"]
def ranked_fixture():
    from research_lab.shadow_rank import BASE,GATES
    data=paper(symbols=6)
    for event in data["events"]:
        n=int(event["ticker"][-1])
        event["ranking"]=dict(gates={k:n!=5 for k in GATES},factors={k:n+1 for k in BASE},
                             index_return=0,index_vol=.1,vol_p80=.2,observed=event["at"],
                             known_at=event["at"],reference_at="2021-12-31T00:00:00Z")
    return data


def test_rank_does_not_use_future():
    from research_lab.shadow_rank import analyze
    data=ranked_fixture()
    def rank():
        rows,times,bars,asof=sr.load(data)
        series=sr.history(rows,times,bars,asof,data["policy"],1)
        return analyze(series,1000,sv.scorebook)
    a=rank()
    assert a["eligible"]==5*112 and a["paired"]==5*110
    assert a["factors"]["range"]["rank"]["sessions"]==110
    assert len(a["comparison"]["random_pct"])==20
    data["bars"][4]["adjusted"]*=2
    b=rank()
    assert a["candidates"]==b["candidates"] and a["factors"]!=b["factors"]
    data["events"][1]["ranking"]["known_at"]=data["closes"][2]
    with pytest.raises(ValueError):
        sr.load(data)


def test_missing_vote_is_not_rejection():
    data=ranked_fixture()
    for e in data["events"]:
        e["votes"].pop("gemini")
    out=sv.evaluate(data)
    assert out["horizons"]["1"]["shadow"]["comparison"]["paired"]==0
    assert out["horizons"]["1"]["double_cost"]["random_mean"] is None
    assert out["coverage"]["gemini"]["absent"]==len(data["events"])


def test_explain_coin_budget():
    from minhoview_ui_v2 import coin_quota_reason
    q=dict(caps={"UPBIT":7},daily_remaining=92,daily_by_source={"UPBIT_PAPER_BOT_ASTRA_PRIMARY":5,
           "UPBIT_PAPER_REVIEW":1,"UI_ASTRA_PRIMARY":2})
    before=deepcopy(q)
    result=coin_quota_reason(q)
    assert "6/6" in result and "복기 1" in result and "매도 보호 1" in result and q==before
    q["daily_by_source"]={"UPBIT_PAPER_BOT_EXIT":1}
    assert "잔여 6" in coin_quota_reason(q)
def test_artifact_frozen_order_and_no_overwrite(tmp_path):
    from research_lab.study_cli import run
    data=paper()
    uid=run(data,tmp_path)
    assert len(list((tmp_path/uid).glob("*.json")))==3
    with pytest.raises(FileExistsError):
        run(data,tmp_path)
    with pytest.raises(FileNotFoundError):
        run(data,tmp_path,final=True)
    with pytest.raises(ValueError):
        run(data,tmp_path,freeze=True,now=sr.timestamp(data["asof"]))
    before=deepcopy(data)
    before["asof"]=data["boundaries"][1]
    before["events"]=[r for r in before["events"] if r["at"]<data["boundaries"][2]]
    before["asof"]=before["events"][-1]["at"]
    before["bars"]=[r for r in before["bars"] if r["known_at"]<=before["asof"]]
    run(before,tmp_path,freeze=True,now=sr.timestamp(before["asof"]))
    run(data,tmp_path,final=True)
    with pytest.raises(FileExistsError):
        run(data,tmp_path,final=True)


def test_legacy_review_is_not_imputed():
    from research_lab.observer import project
    a={"session":{"candidates":0},"ai_decisions":[dict(ticker="KRW-TEST",timestamp="2026-12-31T08:59:59+09:00",
           action="BUY",approved=False,gpt_shadow={"status":"ok","reason":"test"},gemini_advisory={"status":"ok"})]}
    x=project("UPBIT",a,"2027-01-01T08:00:00+09:00")
    assert x["steps"][1]["n"]==0 and x["steps"][0]["n"] is None
    assert x["judgments"][0]["gemini_used"] is None
    assert not x["judgments"][0]["eligible_training"]


def test_public_comparison_no_order_or_credentials(tmp_path):
    from research_lab.observer import observe,KST
    root=tmp_path/"output"
    fake=datetime(2027,1,1,9,0,3,tzinfo=KST)
    original={}
    for key in sr.HORIZONS:
        p=tmp_path/key
        content=json.dumps({"session":{"buy_checks":{"KRW-X":{}}},"cash":54321,"holdings":{},"account_id":"forbidden"})
        p.write_text(content)
        original[p]=content
    def stub(method,**kw):
        assert method in ("ticker","candles/days")
        if method=="ticker":
            return [dict(market="KRW-BTC",trade_price=10,trade_timestamp=(fake.timestamp()-90)*1000)],"ok"
        return [dict(market="KRW-BTC",candle_date_time_kst="2027-01-01T09:00:00"),
                dict(market="KRW-BTC",candle_date_time_kst="2026-12-31T09:00:00")],"ok"
    result=observe(tmp_path,root,stub,lambda:fake)
    assert result["upbit"]["daily"]["current"]
    assert {i["status"] for i in result["upbit"]["quotes"]}=={"missing","stale"}
    assert "forbidden" not in str(result)
    assert all(p.read_text()==v for p,v in original.items())
    assert (root/"latest.json").is_file()
def test_experience_pair_no_late_text_or_answer():
    from research_lab.paper_context import paired_input
    data=paper(size=70)
    event=deepcopy(data["events"][-1])
    data["events"]=data["events"][:-1]
    data["asof"]=data["closes"][-2]
    data["boundaries"][-1]=data["asof"]
    report=sv.evaluate(data)
    pair=paired_input(report,event,1)
    assert "mock" not in json.dumps(pair) and "reply" not in json.dumps(pair)
    assert pair["evidence"]["eligible"]
    assert pair["with_memory"]!=pair["without"]
    with pytest.raises(ValueError):
        paired_input(report,data["events"][0],1)


def test_panel_and_legacy_fallback(tmp_path,monkeypatch):
    from research_lab.review_panel import render
    from research_lab.study_cli import run
    from unittest.mock import MagicMock
    import inspect
    monkeypatch.setattr(Path,"home",classmethod(lambda cls:tmp_path))
    st=MagicMock()
    st.selectbox.side_effect=lambda title,values,**kwargs:list(values)[0]
    run(paper(),tmp_path/".mv-review"/"swing")
    render(st,"UPBIT",{"holdings":{},"cash":1000,"initial_capital":1000,"history":[],"session":{}})
    assert st.selectbox.call_count==2 and st.dataframe.call_count>=3
    assert "submit(" not in inspect.getsource(render)
def test_qlib_prefix_fixture():
    import pandas as pd
    from research_lab.shadow_rank import point_factors
    idx=pd.date_range("2024-02-01",periods=90,tz="UTC")
    df=pd.DataFrame({"open":100.,"high":105.,"low":90.,"close":[100+i%5 for i in range(90)],
                     "volume":10000.,"known_at":[t.isoformat() for t in idx]},index=idx)
    snap=idx[-5].isoformat()
    out=point_factors(df,snap,.01,1e6)
    df.loc[idx[-2],"close"]=1e6
    assert out==point_factors(df,snap,.01,1e6)
    with pytest.raises(ValueError):
        point_factors(df,snap,.01,1e6,flow=dict(at=snap,known_at=idx[-1].isoformat(),value=10))


def test_gemini_no_vote_and_unknown_final():
    data=paper()
    original=data["events"][0]
    original["votes"]["gemini"].pop("standalone")
    row=sr.load(data)[0][0]
    assert row["votes"]["gemini"] is None
    assert row["record"]["votes"]["gemini"]["used"] is True


def test_funnel_to_shadow_card_and_all_cash():
    from research_lab.review_panel import account_card
    import importlib
    ui=importlib.import_module(next(Path(".").glob("*_ui_v2.py")).stem)
    for market in sr.HORIZONS:
        d=paper(market)
        r=sv.evaluate(d)
        assert r["by_stage"]["final/PASS"]==56
        assert r["horizons"]["1"]["virtual"]["fills"]>0
        assert r["decisions"] and r["coverage"]["team"]["used"]==112
        acc=dict(cash=799,initial_capital=1000,holdings={"fixture":dict(shares=2,current_price=100)},
                 history=[dict(equity=999)],trade_logs=[{"fee_tax":1}],session={"frames":30,"candidates":0})
        card=account_card(acc)
        assert card["모의 체결"]==1 and card["청산"]==0
        assert ui.completed_metric(0,0)[0]=="미산정"
def test_market_data_and_dashboard_read_only(tmp_path):
    from research_lab.observer import project
    from research_lab.review_panel import account_card
    for market in sr.HORIZONS:
        data=paper(market)
        ev=data["events"][0]
        paper_log=dict(session={"checked":ev["at"],"last_scan":sr.timestamp(ev["at"]).timestamp()},
            ai_decisions=[dict(timestamp=ev["at"],action="BUY",ticker=ev["ticker"],approved=True,
                               gpt_shadow=dict(status="ok",approved=True),gemini_advisory=dict(status="ok"))],
            cash=799,holdings={ev["ticker"]:dict(shares=2,current_price=100)},history=[{"equity":999}],
            trade_logs=[dict(quantity=2,fee_tax=1)],initial_capital=1000)
        original=deepcopy(paper_log)
        observed=project(market,paper_log,ev["at"])
        assert observed["coverage"]=={"PASS":1}
        assert sum(observed["coverage"].values())==len(paper_log["ai_decisions"])
        assert all(e["state"]=="UNKNOWN" for e in observed["judgments"][0]["stages"][:5])
        assert account_card(paper_log)["모의 체결"]==1
        assert original==paper_log


def test_snapshot_no_future_training(tmp_path):
    from research_lab.study_cli import run
    d=paper()
    frozen=deepcopy(d)
    frozen["asof"]=d["closes"][int(len(d["closes"])*.8)-1]
    for k in ("bars","events"):
        frozen[k]=[r for r in frozen[k] if r["at"]<=frozen["asof"]]
    run(frozen,tmp_path,freeze=True,now=sr.timestamp(frozen["asof"]))
    d["events"][0]["votes"]["astra"]["reply"]="Backfilled"
    with pytest.raises(ValueError):
        run(d,tmp_path,final=True)


def test_database_independent_probe_read_only(tmp_path,monkeypatch):
    from research_lab import observer as ob
    from research_lab import review_panel as ui
    from unittest.mock import MagicMock
    at=datetime.now(ob.KST)
    for market in sr.HORIZONS:
        a=dict(session={},ai_decisions=[dict(timestamp=at.isoformat(),ticker="TEST",action="BUY",
             approved=True,gpt_shadow={"status":"ok","approved":True})])
        (tmp_path/market).write_text(json.dumps(a))
    def offline(*a,**kw):
        raise TimeoutError("credential must never be printed")
    root=tmp_path/"private"
    out=ob.observe(tmp_path,root,offline,lambda:at)
    assert out["upbit"]["error"]=="TimeoutError"
    ledger=root/"latest.json"
    before=ledger.read_bytes()
    assert b"credential" not in before and b"TEST" not in before
    widget=MagicMock()
    ui.read_probe(widget,ledger)
    assert widget.warning.called and before==ledger.read_bytes()
    out=ob.observe(tmp_path,root,offline,lambda:at+timedelta(minutes=5))
    assert out["markets"]["UPBIT"]["archived"]==1 and not out["markets"]["UPBIT"].get("conflicts")

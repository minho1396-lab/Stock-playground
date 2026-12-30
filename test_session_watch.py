"""Market clock, quote quality and isolated paper account replay. No broker access."""
from datetime import datetime,date
from zoneinfo import ZoneInfo
import json,time
import pandas as pd
import pytest
import paper_trader as kr
import kiwoom_market as k
import swing_lab as lab
import ai_decider as ai
from session_watch import regular,can_review,intraday_frame


@pytest.mark.parametrize("at,allowed",[
    ("2026-12-30 09:00",True),("2026-12-31 10:01",False),("2027-01-01 09:15",False),
    ("2027-01-04 09:59",False),("2027-01-04 10:00",True),
    ("2027-01-04 15:20",False),("2027-01-04 15:30",False)])
def test_entry_hour(at,allowed):
    assert regular("KRX",datetime.fromisoformat(at),True)==allowed


def test_other_markets():
    assert regular("UPBIT",datetime(2026,12,31,3))
    assert regular("US",datetime(2026,12,30,23,30,tzinfo=k.KST))
    assert regular("US",datetime(2026,7,7,22,30,tzinfo=k.KST))
    assert not regular("US",datetime(2026,12,30,23,29,tzinfo=k.KST))
    assert not regular("US",datetime(2027,1,1,10,tzinfo=k.NY))
    assert can_review(dict(count=1,at=1,price=100),103,5700)
    assert not can_review(dict(count=1,at=1,price=100),100,5700)
    assert not can_review(dict(count=2,at=1,price=100),103,5700)


def test_us_partial_bar_is_temporary():
    f=pd.DataFrame([{"close":10}],index=[pd.Timestamp("20261229")])
    quote=dict(open=10,high=12,low=8,close=11,volume=100)
    g=intraday_frame(f,quote,date(2026,12,30))
    assert len(f)==1 and g.iloc[-1].close==11
    for bad in (dict(volume=0),dict(low=12),dict(close=float('nan'))):
        with pytest.raises(ValueError):
            intraday_frame(f,{**quote,**bad},date(2026,12,30))


@pytest.mark.parametrize("mode",["valid","stale","no_flow","missing","empty","held","bad_final"])
def test_korean_intraday_clock_and_paper(tmp_path,monkeypatch,mode):
    from test_swing_lab import approve,frame
    from datetime import timedelta
    monkeypatch.setenv("LIVE_TRADING","false")
    monkeypatch.setenv("TRADING_KILL_SWITCH","false")
    monkeypatch.setattr(lab,"LAB",tmp_path/"lab")
    stamp=datetime(2027,1,4,10,0,15,tzinfo=k.KST)
    class Clock(datetime):
        @classmethod
        def now(cls,tz=None):
            return stamp.astimezone(tz)
    monkeypatch.setattr(kr,"datetime",Clock)
    monkeypatch.setattr(time,"time",lambda:stamp.timestamp())
    class Feed:
        def kr_snapshots(self,codes):
            return {t:dict(dt="20270104",cntr_tm="090005" if mode=="stale" else "100010",
                           cur_prc="+10000",trde_qty="50000") for t in codes}
        def provisional_flow(self,t,now):
            if mode=="no_flow":
                return None
            return dict(as_of="100000",foreign=10,institution=20)
        def kr_quote(self,t):
            if mode=="bad_final":
                raise k.QuoteError("no fill")
            return dict(close=10000,depth=20,timestamp=stamp.timestamp()-1)
    monkeypatch.setattr(k,"market",lambda:Feed())
    monkeypatch.setattr(kr,"evaluate_trade_candidate_sync",approve)
    monkeypatch.setattr(kr,"_kr_quote",lambda t:Feed().kr_quote(t) if mode!="bad_final" else None)
    monkeypatch.setattr(lab,"rank",lambda df,*args:df)
    account_path=tmp_path/"account.json"
    queue=tmp_path/"signals.json"
    candles=frame()
    candles.index=pd.bdate_range(end="20261230",periods=len(candles))
    candles.iloc[-1]=[9950,10100,9900,10000,45000]
    df=pd.DataFrame([{"티커":"005930","현재가":10000,"추천손절(-2ATR)":9500,
                      "1차익절(+3ATR)":11000,"외인(억)":3}])
    if mode!="missing":
        queue.write_text(json.dumps(dict(day="20261230",source="KIWOOM",regime="pullback",
            candidates=[] if mode=="empty" else df.to_dict("records"),
            frames={"005930":candles.to_json(orient="split",date_format="iso")})))
    a=kr._kr_session(account_path,queue,stamp)
    s=a["session"]
    assert not a.get("broker_orders")
    assert s["checked"]==stamp.isoformat()
    assert bool(a["holdings"])==(mode in {"valid","no_flow","held"})
    if mode=="stale":
        assert s["selection"]["total"]==1 and not s["tape"] and s["scan_state"]!="정상"
    if mode=="empty":
        assert s["selection"]["total"]==0 and s["scan_state"]=="정상"
    if mode=="missing":
        assert s["scan_state"]!="정상"
    if mode=="held":
        a=kr._kr_session(account_path,queue,stamp+timedelta(minutes=1))
        assert a["session"]["selection"]["held"]==1 and len(a["trade_logs"])==1


def test_persistent_counts(tmp_path):
    path=tmp_path/"calls.json"
    a=ai._new_quota_ledger("2026-12-29")
    a.update(daily_calls=12,kst_history={"2026-12-30":{"KR_PAPER_BOT_ASTRA_PRIMARY":10,"KR_PAPER_REVIEW":1,"UPBIT_PAPER_REVIEW":1}})
    ai._save_quota_ledger_unlocked(a,path)
    new=ai._load_quota_ledger_unlocked(path,"2026-12-30")
    assert new["daily_calls"]==0 and sum(new["kst_history"]["2026-12-30"].values())==12
    assert new["closed_periods"]["2026-12-29"]["daily_calls"]==12

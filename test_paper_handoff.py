"""Synthetic private-account data. Broker transports must never be used."""
import sqlite3
import pytest
from paper_handoff import PaperOrders,reconcile,MARKETS,readiness
from broker_adapters import KiwoomBrokerAdapter, UpbitBrokerAdapter, OrderGuard, RiskGuardConfig


@pytest.fixture(params=[("KRX","005930",10,10000),("US","AMZN",2,220),
                        ("UPBIT","KRW-BTC",.001,100000000)])
def sample(request):
    m,t,q,p=request.param
    return dict(market=m,ticker=t,qty=q,price=p,cap=200000,available=200000,approved=True,
                now=100,stamp=99,signal="test",side="BUY",session_open=True)


def test_timeout_partial_restart_and_cancel(tmp_path,sample):
    path=tmp_path/"trial.sqlite"
    orders=PaperOrders(path)
    uid=orders.reserve(**sample)
    assert orders.event(uid,"timeout","UNKNOWN",0,0,0)
    orders=PaperOrders(path)
    assert orders.pending()[0]["state"]=="UNKNOWN"
    with pytest.raises(ValueError,match="pending cash"):
        orders.reserve(**dict(sample,signal="new"))
    half=sample["qty"]/2
    cost=half*sample["price"]
    assert orders.event(uid,"a","PARTIAL",half,cost,1,"sim1")
    assert not orders.event(uid,"a","PARTIAL",half,cost,1,"sim1")
    for qty in [0,3*half]:
        with pytest.raises(ValueError):
            orders.event(uid,"wrong","PARTIAL",qty,cost,1,"sim1")
    orders.event(uid,"b","CANCELLED",half,cost,1,"sim1")
    assert not orders.pending()
    with pytest.raises(sqlite3.IntegrityError):
        orders.reserve(**sample)


def test_sell_and_fill(tmp_path,sample):
    orders=PaperOrders(tmp_path/"test.db")
    sell=dict(sample,side="SELL")
    with pytest.raises(ValueError):
        orders.reserve(**sell)
    uid=orders.reserve(**dict(sell,sellable=sample["qty"]))
    assert orders.event(uid,"1","OPEN",0,0,0,"sim")
    assert orders.event(uid,"2","FILLED",sample["qty"],sample["qty"]*sample["price"],1,"sim")
    assert orders.pending()==[]
    with pytest.raises(ValueError):
        orders.event(uid,"3","OPEN",0,0,0)


def test_reject_unsafe_intents(tmp_path,sample):
    orders=PaperOrders(tmp_path/"test.db")
    for patch in [dict(price=float('nan')),dict(qty=0),dict(session_open=False),dict(approved=False),
                  dict(available=0),dict(cap=1),dict(stamp=101),dict(stamp=80)]:
        with pytest.raises(ValueError):
            orders.reserve(**dict(sample,**patch))
    assert not orders.pending()


def test_snapshot(sample):
    m,t,q=sample["market"],sample["ticker"],sample["qty"]
    row=dict(symbol=t,held=q,sellable=q)
    snapshot=dict(market=m,account_ref="fixture",available=1000,currency=MARKETS[m],complete=True,
                  timestamp=99,open_orders=[],pending_settlement=[],positions=[row])
    expected=dict(snapshot,positions={t:row})
    assert tuple(map(float,reconcile(snapshot,expected,100)[t]))==(q,q)
    for changes in [dict(account_ref="other"),dict(currency="EUR"),dict(complete=False),dict(timestamp=0),
                    dict(open_orders=[1]),dict(pending_settlement=[1]),dict(available=0),
                    dict(positions=[]),dict(positions=[row,row]),dict(positions=[dict(row,sellable=q+1)])]:
        with pytest.raises(ValueError):
            reconcile(dict(snapshot,**changes),expected,100)


def test_offline_adapters(monkeypatch):
    class NoNetwork:
        def __getattr__(self,key):
            pytest.fail("network is forbidden")
    guard=OrderGuard(RiskGuardConfig(live_trading=False,daily_max_orders=10))
    stock=KiwoomBrokerAdapter("placeholder","placeholder","",is_paper=True,session=NoNetwork(),guard=guard)
    coin=UpbitBrokerAdapter("placeholder","placeholder",session=NoNetwork(),guard=guard)
    for side in ("BUY","SELL"):
        out=[stock.submit_kr_order(ticker="005930",side=side,quantity=1,price=10000),
             stock.submit_us_order(ticker="AMZN",side=side,quantity=1,exchange="NASD",price=100),
             coin.submit_market_order(market="KRW-BTC",side=side,krw_amount=10000,volume=.0001,estimated_price=1e8)]
        assert all(r.dry_run and r.accepted for r in out)


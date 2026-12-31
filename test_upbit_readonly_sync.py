import json
import sqlite3

import pytest

import upbit_readonly_sync as sync


def test_read_only(monkeypatch):
    monkeypatch.setattr(sync.requests,"get",lambda *a,**k:pytest.fail("unexpected network"))
    for path in ("orders","orders/test","withdraws","../orders"):
        with pytest.raises(ValueError):
            sync.read((),path)


def test_mirror_does_not_touch_paper_or_duplicate_fills(tmp_path):
    db=sqlite3.connect(tmp_path/"offline.db")
    def fixture(keys,path,**p):
        if path=="accounts":
            return [dict(currency="KRW",balance="560",locked="0")]
        if p.get("state")=="watch":
            return []
        return [dict(uuid=path,market="KRW-BTC",side="bid",state=p.get("state","done"),
                     executed_volume=".001",paid_fee="3",created_at="2026-12-30")]
    for _ in range(2):
        sync.sync(db,(),fixture)
    assert db.execute("select count(*) from exchange_orders").fetchone()[0]==2
    row=db.execute("select * from snapshot").fetchone()
    assert row[-1]==1 and json.loads(row[2])["KRW"]==["560","0"]
    def bad(keys,path,**p):
        return [] if path=="accounts" else fixture(keys,path,**p)
    with pytest.raises(ValueError):
        sync.sync(db,(),bad)
    assert db.execute("select * from snapshot").fetchone()==row
    db.close()


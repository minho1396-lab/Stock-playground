import ast
import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import minhoview_ui_v2 as mv

class TestMV2(unittest.TestCase):
    def test_zero_not_unknown(self):
        self.assertEqual(mv.display_count(0),"0")
        self.assertEqual(mv.display_count(None),"미확인")
        self.assertEqual(mv.display_count(True),"미확인")

    def test_invalid_count(self):
        for invalid in (-1, float("nan"), float("inf"), "bad", 1.5):
            self.assertEqual(mv.display_count(invalid),"미확인")

    def test_empty_win_rate(self):
        self.assertEqual(mv.completed_metric(0,0)[0],"미산정")
        self.assertEqual(mv.completed_metric(3,2)[0],"66.7%")

    def test_partial_quote(self):
        self.assertIn("부분 시세",mv.valuation_label(1,3))
        self.assertIn("신선도 별도",mv.valuation_label(3,3))
        self.assertEqual(mv.valuation_label(0,0),"장부 기준")

    def test_timestamp(self):
        self.assertEqual(mv.format_time("2026-12-31T17:07:04Z"),"01/01 02:07:04 KST")
        self.assertEqual(mv.format_time("bad"),"미확인")
        self.assertIn("시간대 미표시",mv.format_time("2027-01-01T02:07:04"))

    def test_scan_market_distinctions(self):
        us=mv.scan_snapshot("US",{"session":{"total":30,"frames":30,"stream_bars":30,"technical":0}})
        self.assertEqual(us["scanned"],"30")
        self.assertEqual(us["eligible"],"0")
        self.assertEqual(us["stage"],"기술 조건 통과")
        kr=mv.scan_snapshot("KRX",{"session":{"selection":{"total":18,"with_bars":18,"eligible":18}}})
        self.assertEqual(kr["bars"],"18")
        self.assertEqual(kr["stage"],"장세 조건 통과")
        coin=mv.scan_snapshot("UPBIT",{"session":{"frames":30,"candidates":1}})
        self.assertEqual(coin["scanned"],"미확인")
        self.assertEqual(coin["stage"],"현재가 확인 후보")

    def test_missing_account(self):
        snap=mv.scan_snapshot("US",None)
        self.assertEqual(snap["state"],"조회 오류")
        self.assertEqual(snap["eligible"],"미확인")

    def test_no_inference_of_health(self):
        snap=mv.scan_snapshot("US",{"session":{"checked":"2026-12-31T17:07:04Z"}})
        self.assertEqual(snap["state"],"점검 기록 있음")
        self.assertEqual(snap["eligible"],"미확인")

    def test_db_missing_read_only(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"not_created.sqlite"
            self.assertIsNone(mv.review_counts(path,"KRX"))
            self.assertFalse(path.exists())

    def test_distinct_votes_and_filtering(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"data.sqlite"
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript("""
                CREATE TABLE votes(id INTEGER, market TEXT, action TEXT, result TEXT);
                CREATE TABLE outcomes(vote INTEGER, horizon INTEGER, net REAL);
                INSERT INTO votes VALUES(1,'US','BUY','approve'),(2,'US','BUY','reject'),
                (3,'US','BUY','unavailable'),(4,'US','LEGACY','approve'),
                (5,'KRX','BUY','approve'),(6,'US','BUY','no_fill');
                INSERT INTO outcomes VALUES(1,3,0.1),(1,5,0.2),(2,3,NULL),
                (3,3,0.1),(4,3,0.1),(5,3,0.1),(6,3,0.1);
                """)
            before=path.read_bytes()
            counts=mv.review_counts(path,"US")
            self.assertEqual(counts,{"approved":1,"rejected":1,"unavailable":1,"no_fill":1,"result_available":1,"eligible":2})
            self.assertEqual(path.read_bytes(),before)

    def test_bad_db_no_false_zero(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"bad.sqlite"
            path.write_bytes(b"bad data")
            self.assertIsNone(mv.review_counts(path,"US"))

    def test_holding_details_display(self):
        records=mv.holding_details({"A":{"name":"Alpha","shares":2,"current_price":10},
                                    "B":{"shares":1,"buy_price":5}},
                                   {"A":SimpleNamespace(price=15)}, 100)
        self.assertEqual(records,[{"ticker":"A","name":"Alpha","weight_pct":30.0},
                                  {"ticker":"B","name":"B","weight_pct":5.0}])
        self.assertIsNone(mv.holding_details({"Z":{}},{},100)[0]["weight_pct"])

    def test_app_has_four_main_and_lazy_submenus(self):
        source=Path(__file__).with_name("app.py").read_text(encoding="utf8")
        self.assertIn('key="mv_main_tab"',source)
        self.assertIn('key="mv_market_bots"',source)
        self.assertIn('key="mv_market_tools"',source)
        self.assertIn('if scenario_tab.open:',source)
        self.assertNotIn('ai_sim_budget',source)
        self.assertIn('budget=None,',source)
        self.assertIn('selected_market=chart_exchange, show_ledger=False',source)
        self.assertNotIn('def _render_ai_center_tab',source)
        ast.parse(source)
        ui=Path(__file__).with_name("astra_ui.py").read_text(encoding="utf8")
        node=next(n for n in ast.parse(ui).body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=="NAV" for x in n.targets))
        self.assertEqual(list(ast.literal_eval(node.value)),["통합 홈","봇 관리","학습센터","시장분석"])

    def test_account_error_values_not_fabricated(self):
        source=Path(__file__).with_name("app.py").read_text(encoding="utf8")
        fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="_summarize_bot_account")
        scope={"Any":object,"LiveQuote":object,"mv2":mv}
        mod=ast.Module(body=[fn],type_ignores=[])
        exec(compile(mod,"<test>","exec",flags=__import__("__future__").annotations.compiler_flag),scope)
        out=scope["_summarize_bot_account"](lambda:None,default_initial=10000,currency="USD")
        self.assertIsNone(out["equity"])
        self.assertIsNone(out["holdings_count"])
        self.assertFalse(out["ok"])

    def test_mixed_valuation(self):
        source=Path(__file__).with_name("app.py").read_text(encoding="utf8")
        fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="_summarize_bot_account")
        scope={"Any":object,"LiveQuote":object,"mv2":mv}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"<test>","exec",flags=__import__("__future__").annotations.compiler_flag),scope)
        account={"initial_capital":1000,"cash":800,"history":[],"holdings":{"A":{"current_price":100,"shares":1},"B":{"current_price":100,"shares":1}}}
        out=scope["_summarize_bot_account"](lambda:account,default_initial=1000,currency="USD",live_quotes={"A":SimpleNamespace(price=110)})
        self.assertEqual(out["equity"],1010)
        self.assertIn("부분 시세",out["valuation_state"])

if __name__=="__main__":
    unittest.main()


def test_saved_decision_separates_advice_and_final():
    from astra_ui import decision_details
    lines = []
    decision_details(SimpleNamespace(text=lines.append), {
        "approved": False, "reason": "체결 조건 보류",
        "gpt_shadow": {"approved": True, "score": 82, "reason": "저장된 의견"},
        "gemini_advisory": {"status": "TimeoutError"},
        "entry_price": 100, "stop_price": 95, "target_price": 110,
    })
    assert "최종판정  보류" in lines
    assert "Astra 자체 판정  승인" in lines
    assert "기록 기준 손익비  2.00배" in lines
    assert "Gemini 상태  TimeoutError" in lines
    assert "Gemini 저장 자문  미기록" in lines


def test_missing_targets_are_not_generated():
    from astra_ui import decision_details
    lines = []
    decision_details(SimpleNamespace(text=lines.append), {"buy_price": 200})
    assert "기록 기준 손익비  미기록" in lines
    assert "Astra 자체 판정  미기록" in lines

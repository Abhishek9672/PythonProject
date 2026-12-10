"""Every pipeline stage carries live reasons (why it passes or fails, with numbers)."""
from __future__ import annotations

from tests.helpers import Base, b


class TestPipelineReasons(Base):
    def test_side_selection_lists_each_side_and_practice(self) -> None:
        R = {
            "price": 25738.5, "vwap": 25859.4, "atr_pts": 24.2, "regime": "DOWN", "thr": 0.0, "ev_margin_live": 0.1,
            "sides": {
                "CALL": {"ev_live": -2.83, "p_win": 0.43, "blocked_wrong_way": True, "blocked_structure": True,
                         "structure_reason": "CALL lacks trigger (need ORH/day-high break)"},
                "PUT": {"ev_live": -2.14, "p_win": 0.39, "blocked_structure": True,
                        "structure_reason": "PUT stretched -5.00x ATR below VWAP (< -2.0x ATR) — wait for pb_in_dn pullback"},
            },
            "quote": {"ok": True, "strike": 25750, "leg": "PE", "bid": 149.5, "ask": 149.9, "spread_pts": 0.4},
            "quality": {"score": 65, "min_score": 55, "components": {"edge": 0, "spread": 15}},
            "event_gate": {"ok": True, "reasons": []},
            "time_gate": {"ok": True, "reasons": [], "mins_to_squareoff": 66},
            "room_gate": {"ok": True, "detail": "Clear ≥ 34.0p ahead for PUT"},
        }
        pipe = {"stages": [{"id": i, "ok": True, "summary": ""} for i in
                           ("day_context", "side_selection", "confirmation", "room_to_profit", "risk_and_size", "in_trade_mgmt")]}
        gates = {"gates": [{"id": "edge_quality", "ok": False, "reason": "no profitable side"},
                           {"id": "risk_budget", "ok": True, "label": "Shared Risk Budget", "reason": "Day net ₹0"}]}
        prac = {"ok": False, "checks": [{"name": "strategy setup", "ok": False, "detail": "no 8-playbook setup triggered on this bar"}]}
        b.enrich_pipeline_reasons(pipe, R, gates, prac, None)
        st = {s["id"]: s["reasons"] for s in pipe["stages"]}
        side = " | ".join(st["side_selection"])
        self.assertIn("PUT: stretched -5.00x ATR", side)
        self.assertIn("CALL: lacks trigger", side)
        self.assertIn("against trend: regime DOWN, price -121 pts vs VWAP", side)
        self.assertIn("EV -2.14p after costs", side)
        self.assertIn("no 8-playbook setup triggered", side)
        self.assertIn("✗ Profit side: no profitable side", side)
        self.assertIn("Edge gap between sides +0.10p", side)
        self.assertTrue(any("zero: edge" in x for x in st["confirmation"]))
        self.assertTrue(all(isinstance(v, list) and v for v in st.values()))

    def test_never_raises_on_missing_data(self) -> None:
        pipe = {"stages": [{"id": "side_selection", "ok": False}]}
        b.enrich_pipeline_reasons(pipe, None, None, None, None)
        self.assertEqual(pipe["stages"][0]["reasons"], [])

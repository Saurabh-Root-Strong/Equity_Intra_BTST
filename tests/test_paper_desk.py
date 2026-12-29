"""One-click paper trades (eqbtst/paper_desk.py). No test reaches the network or the real file."""
import datetime as dt
import json

import pytest

from eqbtst import index_fno as f
from eqbtst import paper_desk as pd_

DAY, E = dt.date(2026, 12, 29), "2026-12-29"
OPT = {"kind": "CE", "exp": E, "k": 25250.0, "chain": E}
FUT = {"kind": "FUT", "exp": E, "k": None, "chain": E}


def chain(hm, u=25242.0, cb=33.6, ca=33.7):
    ks = [[25050.0 + 50 * i, 33.65, 0, 1, 0, 1, None, cb, ca, 37.0, 0, 1, 0, 1, None, 36.9, 37.1] for i in range(8)]
    return {"t": f"{DAY}T{hm}", "e": E, "u": u, "k": ks}


def futs(hm, px=25250.0, s=25240.0):
    return {"t": f"{DAY}T{hm}", "s": s, "F": {E: [px, 25368.8, 9.0, 1.0, 1.0]}}


@pytest.fixture
def desk(tmp_path, monkeypatch):
    class D:
        now = dt.datetime.combine(DAY, dt.time(12, 14))

        def at(self, hm):
            self.now = dt.datetime.combine(DAY, dt.time.fromisoformat(hm))

        def log(self, kind, *rows):
            with f._path(kind, "NIFTY", DAY).open("a") as h:
                h.write("".join(json.dumps(r) + "\n" for r in rows))

        def buy(self, inst=OPT, side="BUY", lots=1):
            return pd_.place("NIFTY", DAY, inst, side, lots, 65, [["a", "SHORT", "LONG"]])
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pd_, "ask_fyers", lambda *a: None)
    d = D()
    monkeypatch.setattr(f, "_now", lambda: d.now)
    d.log("chain", chain("12:13:30"))
    d.log("fut", futs("12:12:30"))
    return d


def test_buys_pay_the_ask_and_sells_get_the_bid(desk):
    assert desk.buy().startswith("Bought 25,250 Call × 1 lot at 33.70")
    assert desk.buy(side="SELL", lots=2).startswith("Sold 25,250 Call × 2 lots at 33.60")
    a, b = pd_.trades()
    assert (a["qty"], b["qty"], a["rows"]) == (65, 130, [["a", "SHORT", "LONG"]])


def test_future_follows_the_index_since_its_late_reading_and_pays_half_the_spread(desk):
    desk.buy(FUT)
    assert pd_.trades()[0]["px"] == round(25252 * 1.00005, 2)               # 25,250 + the index's 2 points


def test_live_future_is_used_only_when_it_is_the_same_month(desk, monkeypatch):
    q = {"t": desk.now, "u": 25242.0, "k": {}, "fp": 25260.0, "fp_prev": 25368.8}
    monkeypatch.setattr(pd_, "ask_fyers", lambda *a: q)
    assert pd_.fill("NIFTY", FUT, "BUY", desk.now)["px"] == round(25260 * 1.00005, 2)
    q["fp_prev"] = 25526.4                                                  # January's previous close
    assert pd_.fill("NIFTY", FUT, "BUY", desk.now)["px"] == round(25252 * 1.00005, 2)


def test_one_odd_futures_reading_does_not_move_the_price(desk):
    desk.log("fut", *[futs(f"12:13:{i:02d}") for i in range(4)], futs("12:13:50", px=25290.0))
    assert pd_.fut_px("NIFTY", DAY, E, desk.now, 25242.0)[0] == 25252.0


def test_live_price_is_of_the_expiry_asked_for(monkeypatch):
    """29 Dec 2026, expiry day: the table reads 5 Jan while Fyers answers with 29 Dec first."""
    from eqbtst import fyers_chain as fc
    asked = []

    def get(code, epoch):
        asked.append(epoch)
        px = 211.0 if epoch == "J" else 33.0
        return {"s": "ok", "data": {"expiryData": [{"date": "29-12-2026", "expiry": "D"}, {"date": "05-01-2027", "expiry": "J"}],
                "optionsChain": [{"option_type": "", "strike_price": -1, "ltp": 25242.0, "fp": 25245.0, "fpch": -123.8},
                                 {"option_type": "CE", "strike_price": 25200, "ltp": px, "bid": px - 1, "ask": px + 1}]}}
    monkeypatch.setattr(fc, "why_not", lambda *a: None)
    monkeypatch.setattr(fc, "_get", get)
    monkeypatch.setattr(fc, "_EXP", {})
    q = pd_.ask_fyers("NIFTY", "2027-01-05")
    assert asked == ["", "J"] and q["k"][25200.0]["CE"] == (211.0, 210.0, 212.0) and round(q["fp_prev"], 1) == 25368.8
    assert pd_.ask_fyers("NIFTY", "2026-12-29")["k"][25200.0]["CE"][0] == 33.0
    assert pd_.ask_fyers("NIFTY", "2027-02-01") is None                     # not listed: never another expiry's price


def test_no_trade_without_a_fresh_price_a_seller_or_an_open_market(desk):
    desk.at("12:15:31")
    assert "last 2 minutes" in desk.buy()
    desk.log("chain", chain("12:15:30", ca=None))
    assert "nobody is selling" in desk.buy()
    assert "nobody is" in desk.buy({**OPT, "k": 99999.0})
    desk.at("15:20")
    assert "after 15:20" in desk.buy()
    desk.at("09:14")
    assert "closed" in desk.buy()
    desk.at("12:16")
    assert "another day" in pd_.place("NIFTY", DAY - dt.timedelta(1), OPT, "BUY", 1, 65, [])
    assert pd_.trades() == []


def test_a_double_click_counts_once_and_a_trade_closes_once(desk):
    desk.buy()
    desk.at("12:14:03")                                                     # an order takes ~2.5 s, so the second click arrives late
    assert "counted once" in desk.buy()
    desk.at("12:14:06")
    desk.buy()
    a, b = pd_.trades()
    assert pd_.close(a["id"]).startswith("Closed") and pd_.close(a["id"]) == "Already closed."
    assert pd_.trades()[1]["x"] is None


def test_what_is_open_closes_itself_at_1525_even_if_the_page_opens_days_later(desk):
    desk.buy()
    desk.log("chain", chain("15:24:40", cb=50.0), chain("15:26:10", cb=90.0))
    desk.at("15:25:30")
    pd_.settle(desk.now)
    assert pd_.trades()[0]["x"] is None                                     # the 15:25 readings may still be coming
    desk.now += dt.timedelta(days=3)
    pd_.settle(desk.now)
    pd_.settle(desk.now)
    x = pd_.trades()[0]["x"]
    assert (x["px"], x["t"][11:16], x["why"]) == (50.0, "15:25", "15:25") and len(pd_._file().read_text().splitlines()) == 2


def test_a_log_that_stopped_early_or_is_gone_is_said(desk):
    desk.buy()
    desk.log("chain", chain("13:00:00", cb=40.0))
    desk.at("16:00")
    pd_.settle(desk.now)
    x = pd_.trades()[0]["x"]
    assert (x["px"], x["t"][11:16], x["src"]) == (40.0, "13:00", "log stopped early")
    desk.at("12:14:10")
    desk.buy(side="SELL")
    f._path("chain", "NIFTY", DAY).unlink()
    desk.at("16:00")
    pd_.settle(desk.now)
    b = pd_.book(pd_.trades())
    assert b.iloc[0]["Out"] == "no price" and b["Net ₹"].isna().iloc[0]


def test_an_option_without_buyers_is_worth_nothing(desk):
    desk.buy()
    desk.log("chain", chain("13:00:00", cb=None))
    desk.at("13:01")
    assert "at 0.00" in pd_.close(pd_.trades()[0]["id"])
    assert pd_.trades()[0]["x"]["px"] == 0.0


def test_net_is_after_charges_on_both_sides():
    t = {"px": 100.0, "side": "BUY", "qty": 65, "inst": OPT}
    assert 45 < 650 - pd_.net(t, 110.0) < 70
    s = {**t, "side": "SELL"}
    assert pd_.net(s, 110.0) < -650 and pd_.net(s, 90.0) < 650
    fu = {"px": 25000.0, "side": "BUY", "qty": 65, "inst": FUT}
    assert 850 < -pd_.net(fu, 25000.0) < 1000                               # about 14 points of Nifty


def test_the_strikes_are_the_three_nearest_hundreds():
    def near(u):
        return [k for k, _ in pd_.nearest(chain("12:13:30", u=u))]
    assert near(25212.0) == [25100.0, 25200.0, 25300.0] and near(25251.0) == [25200.0, 25300.0, 25400.0]


def test_the_row_shows_the_charges_apart_from_the_move():
    t = {"px": 25218.24, "side": "SELL", "qty": 65, "inst": FUT}
    assert pd_.split(t, 25218.11) == "+0.1 pts = +₹8 − ₹974 charges = :red[**−₹966**]"


def test_a_broken_line_does_not_lose_the_book(desk):
    desk.buy()
    with pd_._file().open("a") as h:
        h.write('{"ev": "clo\n[]\n{"ev": "close", "id": "nobody"}\n')
    assert len(pd_.trades()) == 1


def _app():
    import datetime as dt
    import streamlit as st
    from eqbtst import index_fno as f, paper_desk
    day = dt.date(2026, 12, 29)
    paper_desk.render(st, "NIFTY", day, f._rows(f._path("chain", "NIFTY", day))[-1], f.fut_log("NIFTY", day), [], st.session_state.get("up"))


def test_the_buttons_on_the_page(desk):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_app).run()
    assert not at.exception and len(at.button) == 14                        # future + 3 strikes × call, put; buy, sell each
    at.number_input[0].set_value(2)
    at.button(key=f"pd_NIFTY_PE_{E}_25300.0_SELL").click().run()
    assert not at.exception and "Sold 25,300 Put × 2 lots at 36.90" in at.success[0].value
    assert [b.label for b in at.button][-1] == "Close"
    at.button[-1].click().run()
    assert "Closed" in at.success[0].value and len(at.button) == 14
    at.toggle[0].set_value(True).run()
    assert not at.exception and list(at.dataframe[0].value["Trade"]) == ["Sell 29 Dec 25,300 Put × 2"]
    at.session_state["up"] = "11:00"
    at.run()
    assert len(at.button) == 0 and "timer" in at.caption[0].value

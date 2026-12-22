"""Tải giá đóng cửa 7 tháng gần nhất, xếp hạng cổ phiếu tăng mạnh nhất
theo 1, 3, 6 tháng và ghi ra data.json cho trang index.html.

Chạy tự động mỗi ngày bằng GitHub Actions (.github/workflows/update.yml).
"""
import json
import math
import sys
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vcp  # noqa: E402
import resilience  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOP_N = 30          # số mã giữ lại trong bảng xếp hạng mỗi kỳ
PERIODS = {"1m": 1, "3m": 3, "6m": 6}

US_FALLBACK = [
    ("AAPL", "Apple"), ("MSFT", "Microsoft"), ("NVDA", "NVIDIA"), ("AMZN", "Amazon"),
    ("GOOGL", "Alphabet"), ("META", "Meta Platforms"), ("TSLA", "Tesla"),
    ("AVGO", "Broadcom"), ("JPM", "JPMorgan Chase"), ("LLY", "Eli Lilly"),
    ("V", "Visa"), ("MA", "Mastercard"), ("NFLX", "Netflix"), ("AMD", "AMD"),
    ("COST", "Costco"), ("WMT", "Walmart"), ("ORCL", "Oracle"), ("PLTR", "Palantir"),
    ("CRM", "Salesforce"), ("XOM", "Exxon Mobil"),
]


def load_us_universe():
    """Danh sách S&P 500 từ Wikipedia; lỗi thì dùng danh sách dự phòng."""
    try:
        import requests
        html = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": "Mozilla/5.0 (stock-radar; GitHub Actions)"},
            timeout=30,
        ).text
        table = pd.read_html(StringIO(html), attrs={"id": "constituents"})[0]
        rows = [(str(s).replace(".", "-"), str(n)) for s, n in zip(table["Symbol"], table["Security"])]
        if len(rows) > 400:
            return rows
    except Exception as e:  # noqa: BLE001
        print("Không đọc được S&P 500 từ Wikipedia:", e, file=sys.stderr)
    return US_FALLBACK


def load_csv(name):
    df = pd.read_csv(ROOT / name)
    return list(zip(df["ticker"], df["name"]))


MARKETS = {
    "us": {"label": "Mỹ", "universe": "S&P 500", "currency": "USD", "benchmark": ("^GSPC", "S&P 500"), "loader": load_us_universe},
    "jp": {"label": "Nhật", "universe": "75 mã vốn hóa lớn", "currency": "JPY", "benchmark": ("^N225", "Nikkei 225"), "loader": lambda: load_csv("tickers_jp.csv")},
    "vn": {"label": "Việt Nam", "universe": "50 mã HOSE lớn", "currency": "VND", "benchmark": ("^VNINDEX.VN", "VN-Index"), "loader": lambda: load_csv("tickers_vn.csv")},
    "gb": {"label": "Vàng & BTC", "universe": "Vàng và Bitcoin", "currency": "USD", "benchmark": None,
           "loader": lambda: [("GC=F", "Vàng (USD/oz)"), ("BTC-USD", "Bitcoin")]},
}


FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def download_ohlcv(tickers, period="5y"):
    """Giá mở/cao/thấp/đóng cửa đã điều chỉnh và khối lượng, 18 tháng (đủ cho MA200 trên cả biểu đồ).
    Trả về dict: tên trường -> DataFrame (mỗi cột là một mã)."""
    import yfinance as yf
    parts = {f: [] for f in FIELDS}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        for attempt in range(3):
            try:
                df = yf.download(chunk, period=period, interval="1d", auto_adjust=True,
                                 progress=False, threads=True, group_by="column")
                for f in FIELDS:
                    if isinstance(df.columns, pd.MultiIndex):
                        parts[f].append(df[f])
                    else:
                        parts[f].append(df[[f]].rename(columns={f: chunk[0]}))
                break
            except Exception as e:  # noqa: BLE001
                print(f"Lỗi tải {chunk[0]}…: {e}", file=sys.stderr)
                time.sleep(5 * (attempt + 1))
        time.sleep(1)
    out = {}
    for f in FIELDS:
        if not parts[f]:
            return {f: pd.DataFrame() for f in FIELDS}
        d = pd.concat(parts[f], axis=1)
        d = d.loc[:, ~d.columns.duplicated()]
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        out[f] = d.sort_index()
    return out


# ---------- Bộ lọc "điều chỉnh trong xu hướng tăng" ----------
CRITERIA = ["above", "trend", "pullback", "volume", "rsi", "reversal"]
STAGES = ["confirmed", "setup", "near", "early", "invalid"]


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, float("nan")))


def screen(o, h, l, c, v, ret3, ret6):
    """Trả về (cờ 6 điều kiện, chỉ báo) cho một mã. Mọi chuỗi đã bỏ NaN và cùng chỉ số."""
    if len(c) < 210:
        return None
    ma20, ma50, ma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    r = rsi(c)
    last = c.iloc[-1]
    f = {}
    # 1. Giá nằm trên MA50 và MA200
    f["above"] = bool(last > ma50.iloc[-1] and last > ma200.iloc[-1])
    # 2. Xu hướng 3 tháng hoặc 6 tháng đang tăng
    f["trend"] = bool((ret3 or 0) > 0 or (ret6 or 0) > 0)
    # 3. Giá điều chỉnh về MA20 hoặc MA50: trong 5 phiên gần nhất, giá thấp nhất chạm
    #    vùng ±1,5% quanh MA20 hoặc MA50, sau khi đã giảm ≥3% từ đỉnh 20 phiên
    w = slice(-5, None)
    lows, m20, m50 = l.iloc[w], ma20.iloc[w], ma50.iloc[w]
    touch = ((lows <= m20 * 1.015) & (c.iloc[w] >= m20 * 0.97)) | ((lows <= m50 * 1.015) & (c.iloc[w] >= m50 * 0.97))
    look = c.iloc[-20:]
    peak_pos = int(look.values.argmax())
    peak = look.iloc[peak_pos]
    low_pos_rel = int(l.iloc[-20:].iloc[peak_pos:].values.argmin()) + peak_pos
    drop = 1 - l.iloc[-20:].iloc[low_pos_rel] / peak
    f["pullback"] = bool(touch.any() and drop >= 0.03 and peak_pos < 19)
    # 4. Khối lượng giảm trong lúc điều chỉnh: KL trung bình từ đỉnh đến đáy nhịp chỉnh
    #    thấp hơn 85% KL trung bình 20 phiên trước đỉnh
    vol20 = v.iloc[-20:]
    seg = vol20.iloc[peak_pos + 1: low_pos_rel + 1]
    base_end = len(v) - 20 + peak_pos + 1
    base = v.iloc[max(0, base_end - 20): base_end]
    f["volume"] = bool(len(seg) >= 2 and base.mean() > 0 and seg.mean() < 0.85 * base.mean())
    # 5. RSI phục hồi từ vùng yếu: RSI14 thấp nhất 10 phiên ≤ 40, nay đã cao hơn ≥5 điểm và đang tăng
    rmin = r.iloc[-10:].min()
    f["rsi"] = bool(rmin <= 40 and r.iloc[-1] >= rmin + 5 and r.iloc[-1] > r.iloc[-2])
    # 6. Tín hiệu đảo chiều tăng ở 1 trong 2 phiên gần nhất: nến xanh và
    #    (đóng cửa vượt đỉnh phiên trước, hoặc nhấn chìm tăng, hoặc nến búa)
    sig = []
    for i in (-1, -2):
        op, hi, lo, cl = o.iloc[i], h.iloc[i], l.iloc[i], c.iloc[i]
        po, ph, pc = o.iloc[i - 1], h.iloc[i - 1], c.iloc[i - 1]
        body, rng = abs(cl - op), hi - lo
        if cl <= op or rng <= 0:
            continue
        if cl > ph:
            sig.append("vượt đỉnh phiên trước")
        elif pc < po and op <= pc and cl >= po:
            sig.append("nhấn chìm tăng")
        elif (min(op, cl) - lo) >= 2 * body and (hi - cl) <= rng / 3:
            sig.append("nến búa")
        if sig:
            break
    f["reversal"] = bool(sig)
    # ---- Phân loại giai đoạn (ưu tiên từ trên xuống) ----
    m20, m50, m200 = ma20.iloc[-1], ma50.iloc[-1], ma200.iloc[-1]
    drop_now = 1 - last / peak
    peak_age = 19 - peak_pos
    near = any(m > 0 and -0.015 <= last / m - 1 <= 0.03 for m in (m20, m50))
    up = f["above"] and f["trend"]
    if m50 > m200 and drop >= 0.05 and (last < m50 * 0.97 or last < m200):
        stage = "invalid"     # setup thất bại: thủng MA50 >3% hoặc thủng MA200
    elif up and f["pullback"] and f["reversal"] and (f["rsi"] or f["volume"]):
        stage = "confirmed"   # đã có tín hiệu xác nhận
    elif up and f["pullback"] and (f["rsi"] or f["volume"]):
        stage = "setup"       # cấu trúc mua, chờ nến xác nhận
    elif up and drop_now >= 0.03 and near:
        stage = "near"        # gần hỗ trợ MA20/MA50
    elif up and 0.03 <= drop_now <= 0.10 and peak_age <= 10:
        stage = "early"       # mới bắt đầu điều chỉnh
    else:
        stage = None
    info = {
        "ma20": r_(ma20.iloc[-1]), "ma50": r_(ma50.iloc[-1]), "ma200": r_(ma200.iloc[-1]),
        "rsi": round(float(r.iloc[-1]), 1), "rsiMin": round(float(rmin), 1),
        "drop": round(float(drop), 4), "sig": sig[0] if sig else None,
        "volRatio": round(float(seg.mean() / base.mean()), 2) if len(seg) and base.mean() > 0 else None,
        "dropNow": round(float(drop_now), 4), "peakAge": peak_age, "stage": stage,
    }
    return [int(f[k]) for k in CRITERIA], info


# ---------- SEPA Trend Template (Mark Minervini) ----------
SEPA = ["Giá trên MA150 & MA200", "MA150 trên MA200", "MA200 đi lên ≥ 1 tháng", "MA50 trên MA150 & MA200",
        "Giá trên MA50", "Cao hơn đáy 52 tuần ≥ 30%", "Cách đỉnh 52 tuần ≤ 25%", "Sức mạnh giá (RS) ≥ 70"]


def sepa_raw(c):
    """7 tiêu chí đầu (tính trên giá đóng cửa) + điểm RS thô kiểu IBD. c: chuỗi giá đã bỏ NaN."""
    if len(c) < 253:
        return None
    ma50, ma150, ma200 = (c.rolling(n).mean() for n in (50, 150, 200))
    last, m50, m150, m200, m200_prev = c.iloc[-1], ma50.iloc[-1], ma150.iloc[-1], ma200.iloc[-1], ma200.iloc[-23]
    w = c.iloc[-252:]
    low52, high52 = w.min(), w.max()
    flags = [last > m150 and last > m200, m150 > m200, m200 > m200_prev, m50 > m150 and m50 > m200,
             last > m50, last >= low52 * 1.30, last >= high52 * 0.75]
    roc = lambda n: c.iloc[-1] / c.iloc[-1 - n] - 1  # noqa: E731
    rs_raw = 2 * roc(63) + roc(126) + roc(189) + roc(252)   # quý gần nhất nặng gấp đôi
    info = {"ma150": r_(m150), "ma200": r_(m200), "ma200Up": round(float(m200 / m200_prev - 1), 4),
            "low52": r_(low52), "high52": r_(high52), "fromLow": round(float(last / low52 - 1), 4),
            "fromHigh": round(float(last / high52 - 1), 4)}
    return [int(bool(f)) for f in flags], float(rs_raw), info


def add_sepa(stats, raws):
    """Xếp hạng RS 1–99 trong cùng thị trường rồi gắn đủ 8 tiêu chí vào từng mã."""
    if not raws:
        return
    big = len(raws) >= 10
    vals = sorted(v[1] for v in raws.values())
    import bisect
    for t, (flags, rs_raw, info) in raws.items():
        if big:
            rating = int(round(1 + 98 * bisect.bisect_left(vals, rs_raw) / max(len(vals) - 1, 1)))
            f8 = rating >= 70
        else:                      # Vàng & BTC: không đủ mã để xếp hạng, dùng "RS thô dương"
            rating, f8 = None, rs_raw > 0
        stats[t]["sp"] = flags + [int(f8)]
        stats[t]["rs"] = rating
        stats[t]["spx"] = info


def pct_rank(values):
    """Thứ hạng phần trăm 0..1 của mỗi giá trị trong danh sách (None -> 0)."""
    vals = sorted(v for v in values if v is not None)
    n = len(vals)
    def f(v):
        if v is None or n < 2:
            return 0.5 if v is not None else 0.0
        import bisect
        return bisect.bisect_left(vals, v) / (n - 1)
    return f


def add_scores(stats):
    """Điểm đáng mua 0–100 (row['sc']) và điểm từng phần (row['sb'])."""
    rows = [x for x in stats.values() if "x" in x]
    if len(rows) >= 10:   # so với cả thị trường
        r3, r6 = pct_rank([x["3m"] for x in rows]), pct_rank([x["6m"] for x in rows])
    else:                 # thị trường ít tài sản (Vàng & BTC): chấm theo mức tăng tuyệt đối
        clamp = lambda v: max(0.0, min(1.0, v))
        r3 = lambda v: 0.0 if v is None else clamp((v + 0.05) / 0.30)
        r6 = lambda v: 0.0 if v is None else clamp((v + 0.10) / 0.50)
    for x in rows:
        i, f = x["x"], dict(zip(CRITERIA, x["f"]))
        p, m20, m50, m200 = x["p"], i["ma20"], i["ma50"], i["ma200"]
        # 1. Xu hướng (30): trên MA200, trên MA50, MA50>MA200, sức mạnh 6 tháng
        trend = 10 * (p > m200) + 5 * (p > m50) + 5 * (m50 > m200) + 10 * r6(x["6m"])
        # 2. Động lượng 3 tháng so với cả thị trường (15)
        mom = 15 * r3(x["3m"])
        # 3. Vị trí so với hỗ trợ MA20/MA50 (20): càng gần (−1,5%..+3%) càng tốt
        dists = [p / m - 1 for m in (m20, m50) if m and p >= m * 0.985]
        d = min(dists) if dists else None
        if d is None:
            pull = 0
        elif d <= 0.03:
            pull = 20
        else:
            pull = max(0.0, 20 - (d - 0.03) * 250)
        # 4. Khối lượng cạn khi chỉnh (10)
        vr = i["volRatio"]
        vol = 3 if vr is None else max(0.0, min(10.0, (1.1 - vr) / 0.4 * 10))
        # 5. RSI (15): vùng 40–60 đẹp nhất, quá mua thì trừ, đang hồi từ vùng yếu thì cộng
        rv = i["rsi"]
        rs = 10 if 40 <= rv <= 60 else 6 if 60 < rv <= 70 else 5 if 30 <= rv < 40 else 2 if rv < 30 else 0
        rs += 5 * f["rsi"]
        # 6. Nến xác nhận đảo chiều (10)
        rev = 10 * f["reversal"]
        total = trend + mom + pull + vol + rs + rev
        if i["stage"] == "invalid":
            total = min(total, 25)
        elif p < m200:
            total = min(total, 40)
        x["sc"] = int(round(total))
        x["sb"] = [round(v) for v in (trend, mom, pull, vol, rs, rev)]


def r_(x):
    return None if x is None or pd.isna(x) else round(float(x), 4)


def period_return(s, months):
    s = s.dropna()
    if len(s) < 5:
        return None
    last_date = s.index[-1]
    target = last_date - pd.DateOffset(months=months)
    before = s[s.index <= target]
    if before.empty:
        # chấp nhận nếu phiên đầu tiên chỉ cách mốc ≤ 7 ngày
        if (s.index[0] - target).days > 7:
            return None
        base_date, base = s.index[0], s.iloc[0]
    else:
        base_date, base = before.index[-1], before.iloc[-1]
    if not base or base <= 0:
        return None
    return float(s.iloc[-1] / base - 1), base_date


def r(x, nd=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def tight_metrics(h, l, c, v):
    """Điểm co hẹp 0–100: biên độ 10 phiên hẹp, hẹp hơn 50 phiên, các khúc 10 phiên hẹp dần,
    khối lượng 10 phiên gần nhất thấp hơn trước đó và giảm dần."""
    n = len(c)
    if n < 60:
        return None
    def rng(a, b):
        hh, ll = np.nanmax(h[a:b]), np.nanmin(l[a:b])
        return (hh - ll) / hh if hh > 0 else np.nan
    cl = lambda x: max(0.0, min(1.0, x))
    r10, r50 = rng(n - 10, n), rng(n - 50, n)
    w = [rng(n - 30, n - 20), rng(n - 20, n - 10), r10]
    vw = [np.nanmean(v[n - 30:n - 20]), np.nanmean(v[n - 20:n - 10]), np.nanmean(v[n - 10:n])]
    vbase = np.nanmean(v[n - 60:n - 10])
    if not (r10 == r10 and r50 and r50 == r50 and vbase and vbase > 0):
        return None
    vd = vw[2] / vbase
    sc = 35 * cl((0.15 - r10) / 0.12) + 15 * cl((0.8 - r10 / r50) / 0.55) + 25 * cl((1.1 - vd) / 0.5)
    sc += 15 if w[0] > w[1] > w[2] else 7 if w[2] < w[0] else 0
    sc += 10 if vw[0] > vw[1] > vw[2] else 5 if vw[2] < vw[0] else 0
    return {"ct": int(round(sc)), "r10": round(float(r10), 4), "vd": round(float(vd), 2)}


def build_market(key, cfg, fetch=download_ohlcv):
    universe = cfg["loader"]()
    names = dict(universe)
    bench_t, bench_name = cfg["benchmark"] or ("", "")
    ohlcv = fetch([t for t, _ in universe] + ([bench_t] if bench_t else []))
    closes = ohlcv["Close"]
    try:
        print(f"{key}: ghi {write_charts(ohlcv, [t for t, _ in universe])} file nến")
    except Exception as e:  # noqa: BLE001
        print(f"{key}: lỗi ghi file nến {e}", file=sys.stderr)
    if closes.empty:
        raise RuntimeError(f"Không có dữ liệu cho {key}")
    closes = closes.loc[:, ~closes.columns.duplicated()]
    latest = closes.dropna(how="all").index.max()

    stats, rankings, keep, sepa_raws = {}, {}, set(), {}
    for t in names:
        if t not in closes:
            continue
        s = closes[t].dropna()
        if s.empty or (latest - s.index[-1]).days > 7:   # bỏ mã ngừng giao dịch
            continue
        row = {"t": t, "n": names[t], "p": r(s.iloc[-1], 2),
               "d": r(s.iloc[-1] / s.iloc[-2] - 1) if len(s) > 1 and s.iloc[-2] else None}
        for p, m in PERIODS.items():
            res = period_return(s, m)
            row[p] = r(res[0]) if res else None
        vv = ohlcv["Volume"][t].reindex(s.index) if t in ohlcv["Volume"] else None
        if vv is not None and len(vv.dropna()) > 20:
            base = vv.iloc[-51:-1].mean()
            row["v"] = round(float(vv.iloc[-1] / base), 2) if base and base > 0 and not pd.isna(vv.iloc[-1]) else None
        sr = sepa_raw(s)
        if sr:
            sepa_raws[t] = sr
        # bộ lọc kỹ thuật
        cols = [ohlcv[f][t] if t in ohlcv[f] else None for f in FIELDS]
        if all(x is not None for x in cols):
            df = pd.concat(cols, axis=1, keys=FIELDS).dropna()
            try:
                tm = tight_metrics(df.High.to_numpy(float), df.Low.to_numpy(float), df.Close.to_numpy(float), df.Volume.to_numpy(float))
                if tm:
                    row.update(tm)
            except Exception as e:  # noqa: BLE001
                print(f"{t}: lỗi điểm co hẹp {e}", file=sys.stderr)
            res = screen(df.Open, df.High, df.Low, df.Close, df.Volume, row["3m"], row["6m"])
            if res:
                row["f"], row["x"] = res
                if res[1]["stage"]:
                    row["s"] = res[1]["stage"]
        stats[t] = row
    add_scores(stats)
    add_sepa(stats, sepa_raws)
    # VCP: chỉ xét mã đang trong xu hướng tăng giai đoạn 2 (SEPA ≥ 7/8)
    for t, x in stats.items():
        if x.get("sp") and sum(x["sp"]) >= 7:
            df = pd.concat([ohlcv[f][t] for f in ("High", "Low", "Close", "Volume")], axis=1).dropna()
            res = vcp.detect(*(df.iloc[:, k].to_numpy(dtype=float) for k in range(4)))
            if res:
                x["vcp"] = res
    for p in PERIODS:
        ranked = sorted((x for x in stats.values() if x[p] is not None), key=lambda x: x[p], reverse=True)
        rankings[p] = [x["t"] for x in ranked[:TOP_N]]
        keep.update(rankings[p])

    scored = sorted((x for x in stats.values() if "f" in x),
                    key=lambda x: (sum(x["f"]), x["3m"] or -9), reverse=True)
    screen_keep = [x["t"] for x in scored if sum(x["f"]) >= 4][:60]
    order = {k: i for i, k in enumerate(STAGES)}
    staged = sorted((x for x in stats.values() if x.get("s")),
                    key=lambda x: (order[x["s"]], -(x["3m"] or -9)))
    stage_counts = {k: sum(1 for x in staged if x["s"] == k) for k in STAGES}
    # biểu đồ chi tiết: các mã của bộ lọc 6 điều kiện + tối đa 120 mã có giai đoạn
    # Mạnh khi thị trường giảm (chỉ thị trường có ≥ 10 mã)
    rsd_info, rsd_list, mline = None, [], None
    if len(names) >= 10:
        try:
            mline, msrc = resilience.market_line(closes, list(names), bench_t)
            P, T, dd_m, rec_m = resilience.decline_window(mline)
            mret = mline.pct_change()
            D, mD = resilience.last_down_day(mline)
            for t, x in stats.items():
                res = resilience.score_stock(closes[t], ohlcv["Volume"][t], P, T, dd_m, rec_m, mret, D)
                if res:
                    x["rsd"] = res
            rsd_list = [x["t"] for x in sorted((x for x in stats.values() if x.get("rsd")),
                                               key=lambda x: (-x["rsd"]["top"], -x["rsd"]["sc"]))]
            rsd_info = {"P": P.strftime("%Y-%m-%d"), "T": T.strftime("%Y-%m-%d"), "dd": round(dd_m, 4),
                        "rec": round(rec_m, 4), "src": bench_name if msrc == "chỉ số" else "Trung bình các mã",
                        "top": sum(1 for t in rsd_list if stats[t]["rsd"]["top"]),
                        "day": None if D is None else {"D": D.strftime("%Y-%m-%d"), "r": round(mD, 4),
                                                        "today": D == mline.index[-1]},
                        "dayLast": round(float(mret.iloc[-1]), 4)}
            # mã chống chịu tốt trong phiên giảm gần nhất
            if D is not None:
                day_list = sorted((x for x in stats.values() if x.get("rsd") and x["rsd"].get("day")
                                   and x["rsd"]["day"]["r"] > mD),
                                  key=lambda x: -(x["rsd"]["day"]["r"] - mD))
                rsd_list = list(dict.fromkeys(rsd_list[:60] + [x["t"] for x in day_list[:40]]))
        except Exception as e:  # noqa: BLE001
            print(f"{key}: lỗi phần mạnh khi giảm {e}", file=sys.stderr)
    rsd_keep = rsd_list[:100]
    by_score = [x["t"] for x in sorted((x for x in stats.values() if "sc" in x), key=lambda x: -x["sc"])]
    sepa_all = sorted((x for x in stats.values() if "sp" in x and sum(x["sp"]) >= 7),
                      key=lambda x: (-sum(x["sp"]), -(x["rs"] or 0)))
    sepa_pass = [x["t"] for x in sepa_all if sum(x["sp"]) == 8]
    vcp_list = [x["t"] for x in sorted((x for x in stats.values() if x.get("vcp")),
                                       key=lambda x: ({"buy": 0, "near": 1, "forming": 2}[x["vcp"]["st"]], -(x["rs"] or 0)))]
    detail_keep = list(dict.fromkeys(vcp_list[:40] + rsd_keep[:40] + by_score[:40] + sepa_pass[:40] + screen_keep + [x["t"] for x in staged]))[:200]
    top_scored = set(by_score[:100])
    keep.update(detail_keep)
    staged_light = {x["t"] for x in staged} - set(detail_keep)

    bench = None
    if bench_t and bench_t in closes and closes[bench_t].notna().sum() > 5:
        keep.add(bench_t)
        bench = {"t": bench_t, "n": bench_name}
        for p, m in PERIODS.items():
            res = period_return(closes[bench_t], m)
            bench[p] = r(res[0]) if res else None

    sub = closes[sorted(keep)].dropna(how="all")
    full_index = sub.index
    sub = sub.iloc[-150:]
    dates = [d.strftime("%Y-%m-%d") for d in sub.index]
    series = {t: [r(v, 4) for v in sub[t].tolist()] for t in sub.columns}
    # chi tiết cho biểu đồ lọc: MA20/50/200, khối lượng, RSI (150 phiên gần nhất)
    detail = {}
    for t in []:  # biểu đồ chi tiết giờ lấy từ file nến ở nhánh charts
        c = closes[t].reindex(full_index)
        cc = c.dropna()
        m = {n: cc.rolling(n).mean().reindex(full_index).iloc[-150:] for n in (20, 50, 150, 200)}
        rr = rsi(cc).reindex(full_index).iloc[-150:]
        vv = ohlcv["Volume"][t].reindex(full_index).iloc[-150:]
        detail[t] = {
            "ma20": [r(x, 4) for x in m[20].tolist()], "ma50": [r(x, 4) for x in m[50].tolist()], "ma150": [r(x, 4) for x in m[150].tolist()],
            "ma200": [r(x, 4) for x in m[200].tolist()],
            "rsi": [r(x, 1) for x in rr.tolist()],
            "vol": [None if pd.isna(x) else int(x) for x in vv.tolist()],
        }
        try:   # nền giá + các nhịp co hẹp để vẽ lên biểu đồ
            bdf = pd.concat([ohlcv[f][t] for f in ("High", "Low", "Close")], axis=1).dropna()
            bi = vcp.base_info(*(bdf.iloc[:, k].to_numpy(dtype=float) for k in range(3)), bdf.index)
            if bi:
                detail[t]["base"] = bi
        except Exception as e:  # noqa: BLE001
            print(f"{t}: lỗi nền giá {e}", file=sys.stderr)

    return {
        "label": cfg["label"], "universe": cfg["universe"], "currency": cfg["currency"],
        "asOf": latest.strftime("%Y-%m-%d"), "count": len(stats),
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stocks": {t: stats[t] for t in (keep | staged_light | top_scored | {x["t"] for x in sepa_all} | set(rsd_keep)) if t in stats},
        "rsd": rsd_info,
        "today": {
            "r": None if mline is None else round(float(mline.pct_change().iloc[-1]), 4),
            "src": None if mline is None else (bench_name if bench_t and bench_t in closes and closes[bench_t].notna().sum() > 120 else "Trung bình các mã"),
            "up": sum(1 for x in stats.values() if (x.get("d") or 0) > 0.001),
            "down": sum(1 for x in stats.values() if (x.get("d") or 0) < -0.001),
            "avg": round(float(np.nanmean([x["d"] for x in stats.values() if x.get("d") is not None])), 4) if stats else None,
        },
        "quotes": [{"t": t, "n": x["n"], "p": x["p"], "d": x.get("d"), "1m": x.get("1m"), "3m": x.get("3m"),
                    "rs": x.get("rs"), "sc": x.get("sc"), "s": x.get("s"), "v": x.get("v"), "ct": x.get("ct"), "r10": x.get("r10"), "vd": x.get("vd"), "sp": int(sum(x["sp"])) if x.get("sp") else None,
                    "up": x["f"][0] if x.get("f") else None,
                    "g": x["rsd"]["sc"] if x.get("rsd") else None, "dc": x["rsd"]["dc"] if x.get("rsd") else None}
                   for t, x in stats.items()],
        "mser": None if mline is None else [r(v, 4) for v in mline.reindex(sub.index).tolist()],
        "sepa": len(sepa_pass),
        "vcp": {k: sum(1 for t in vcp_list if stats[t]["vcp"]["st"] == k) for k in ("buy", "near", "forming")},
        "stages": stage_counts,
        "rankings": rankings, "benchmark": bench,
        "dates": dates, "series": series, "detail": detail,
        "screen": {"criteria": CRITERIA, "list": screen_keep, "counts": [sum(1 for x in scored if sum(x["f"]) == k) for k in range(7)]},
    }


# Giờ mở cửa xấp xỉ theo UTC (dư một chút cho giờ mùa hè/đông và giá đóng cửa)
OPEN_HOURS_UTC = {"jp": range(0, 7), "vn": range(2, 9), "us": range(13, 22), "gb": range(0, 24)}


def markets_to_update(argv):
    """--auto: chỉ cập nhật thị trường đang trong giờ giao dịch; mặc định: tất cả."""
    if "--auto" not in argv:
        return list(MARKETS)
    now = datetime.now(timezone.utc)
    if now.weekday() >= 5:
        return ["gb"]          # cuối tuần chỉ Bitcoin còn giao dịch
    return [k for k, hrs in OPEN_HOURS_UTC.items() if now.hour in hrs]


DATA_DIR = ROOT / "data"
CHART_DIR = ROOT / "charts_out"


def g6(x):
    return None if x is None or pd.isna(x) else float(f"{float(x):.6g}")


def write_charts(ohlcv, tickers):
    """Mỗi mã một file nến: ~320 phiên ngày gần nhất + nến tuần 5 năm (cho biểu đồ nến trên trang)."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for t in tickers:
        if t not in ohlcv["Close"]:
            continue
        df = pd.concat([ohlcv[f][t] for f in FIELDS], axis=1, keys=FIELDS).dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 20:
            continue
        d = df.iloc[-320:]
        w = df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna().iloc[-262:]
        out = {"t": t,
               "d": [x.strftime("%Y-%m-%d") for x in d.index],
               "o": [g6(x) for x in d.Open], "h": [g6(x) for x in d.High], "l": [g6(x) for x in d.Low],
               "c": [g6(x) for x in d.Close], "v": [0 if pd.isna(x) else int(x) for x in d.Volume],
               "wd": [x.strftime("%Y-%m-%d") for x in w.index],
               "wo": [g6(x) for x in w.Open], "wh": [g6(x) for x in w.High], "wl": [g6(x) for x in w.Low],
               "wc": [g6(x) for x in w.Close], "wv": [0 if pd.isna(x) else int(x) for x in w.Volume]}
        (CHART_DIR / f"{t}.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
        n += 1
    return n


def main(fetch=download_ohlcv, out_dir=DATA_DIR, only=None):
    """Ghi data/<thị trường>.json, data/index.json (danh sách) và data/global.json
    (mọi mã đang có giai đoạn, trên toàn bộ thị trường)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    only = list(MARKETS) if only is None else only
    if not only:
        print("Không có thị trường nào đang mở cửa, bỏ qua.")
        return
    for key, cfg in MARKETS.items():
        if key not in only:
            continue
        try:
            m = build_market(key, cfg, fetch)
            (out_dir / f"q_{key}.json").write_text(json.dumps({"m": key, "q": m.pop("quotes")}, ensure_ascii=False,
                                                              separators=(",", ":")), encoding="utf-8")
            (out_dir / f"{key}.json").write_text(json.dumps(m, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            print(f"{key}: {m['count']} mã, ngày {m['asOf']}, giai đoạn {m['stages']}")
        except Exception as e:  # noqa: BLE001
            print(f"{key}: lỗi {e}", file=sys.stderr)   # giữ file cũ
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index, items = {"generated": now, "markets": {}}, []
    for key in MARKETS:
        f = out_dir / f"{key}.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        index["markets"][key] = {k: m.get(k) for k in ("label", "universe", "currency", "asOf", "updated", "count", "stages", "sepa", "vcp", "rsd", "today")}
        for t, x in m["stocks"].items():
            if x.get("s") or x.get("sc") is not None:
                items.append({"t": t, "n": x["n"], "m": key, "p": x["p"], "d": x.get("d"), "s": x.get("s"),
                              "f": x.get("f"), "3m": x.get("3m"), "6m": x.get("6m"), "sc": x.get("sc"),
                              "sp": sum(x["sp"]) if x.get("sp") else None, "rs": x.get("rs"), "vcp": x.get("vcp"),
                              "rsd": x.get("rsd")})
    if not index["markets"]:
        sys.exit("Không thị trường nào có dữ liệu")
    (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    quotes = []
    for key in MARKETS:
        f = out_dir / f"q_{key}.json"
        if f.exists():
            for q in json.loads(f.read_text(encoding="utf-8"))["q"]:
                quotes.append({**q, "m": key})
    (out_dir / "quotes.json").write_text(json.dumps({"generated": now, "q": quotes}, ensure_ascii=False,
                                                    separators=(",", ":")), encoding="utf-8")
    (out_dir / "global.json").write_text(json.dumps({"generated": now, "items": items}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main(only=markets_to_update(sys.argv))

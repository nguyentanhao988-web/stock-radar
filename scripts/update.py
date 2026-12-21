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

import pandas as pd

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
}


FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def download_ohlcv(tickers):
    """Giá mở/cao/thấp/đóng cửa đã điều chỉnh và khối lượng, 18 tháng (đủ cho MA200 trên cả biểu đồ).
    Trả về dict: tên trường -> DataFrame (mỗi cột là một mã)."""
    import yfinance as yf
    parts = {f: [] for f in FIELDS}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        for attempt in range(3):
            try:
                df = yf.download(chunk, period="18mo", interval="1d", auto_adjust=True,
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
    info = {
        "ma20": r_(ma20.iloc[-1]), "ma50": r_(ma50.iloc[-1]), "ma200": r_(ma200.iloc[-1]),
        "rsi": round(float(r.iloc[-1]), 1), "rsiMin": round(float(rmin), 1),
        "drop": round(float(drop), 4), "sig": sig[0] if sig else None,
        "volRatio": round(float(seg.mean() / base.mean()), 2) if len(seg) and base.mean() > 0 else None,
    }
    return [int(f[k]) for k in CRITERIA], info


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


def build_market(key, cfg, fetch=download_ohlcv):
    universe = cfg["loader"]()
    names = dict(universe)
    bench_t, bench_name = cfg["benchmark"]
    ohlcv = fetch([t for t, _ in universe] + [bench_t])
    closes = ohlcv["Close"]
    if closes.empty:
        raise RuntimeError(f"Không có dữ liệu cho {key}")
    closes = closes.loc[:, ~closes.columns.duplicated()]
    latest = closes.dropna(how="all").index.max()

    stats, rankings, keep = {}, {}, set()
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
        # bộ lọc kỹ thuật
        cols = [ohlcv[f][t] if t in ohlcv[f] else None for f in FIELDS]
        if all(x is not None for x in cols):
            df = pd.concat(cols, axis=1, keys=FIELDS).dropna()
            res = screen(df.Open, df.High, df.Low, df.Close, df.Volume, row["3m"], row["6m"])
            if res:
                row["f"], row["x"] = res
        stats[t] = row
    for p in PERIODS:
        ranked = sorted((x for x in stats.values() if x[p] is not None), key=lambda x: x[p], reverse=True)
        rankings[p] = [x["t"] for x in ranked[:TOP_N]]
        keep.update(rankings[p])

    scored = sorted((x for x in stats.values() if "f" in x),
                    key=lambda x: (sum(x["f"]), x["3m"] or -9), reverse=True)
    screen_keep = [x["t"] for x in scored if sum(x["f"]) >= 4][:60]
    keep.update(screen_keep)

    bench = None
    if bench_t in closes and closes[bench_t].notna().sum() > 5:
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
    for t in screen_keep:
        c = closes[t].reindex(full_index)
        cc = c.dropna()
        m = {n: cc.rolling(n).mean().reindex(full_index).iloc[-150:] for n in (20, 50, 200)}
        rr = rsi(cc).reindex(full_index).iloc[-150:]
        vv = ohlcv["Volume"][t].reindex(full_index).iloc[-150:]
        detail[t] = {
            "ma20": [r(x, 4) for x in m[20].tolist()], "ma50": [r(x, 4) for x in m[50].tolist()],
            "ma200": [r(x, 4) for x in m[200].tolist()],
            "rsi": [r(x, 1) for x in rr.tolist()],
            "vol": [None if pd.isna(x) else int(x) for x in vv.tolist()],
        }

    return {
        "label": cfg["label"], "universe": cfg["universe"], "currency": cfg["currency"],
        "asOf": latest.strftime("%Y-%m-%d"), "count": len(stats),
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stocks": {t: stats[t] for t in keep if t in stats},
        "rankings": rankings, "benchmark": bench,
        "dates": dates, "series": series, "detail": detail,
        "screen": {"criteria": CRITERIA, "list": screen_keep, "counts": [sum(1 for x in scored if sum(x["f"]) == k) for k in range(7)]},
    }


# Giờ mở cửa xấp xỉ theo UTC (dư một chút cho giờ mùa hè/đông và giá đóng cửa)
OPEN_HOURS_UTC = {"jp": range(0, 7), "vn": range(2, 9), "us": range(13, 22)}


def markets_to_update(argv):
    """--auto: chỉ cập nhật thị trường đang trong giờ giao dịch; mặc định: tất cả."""
    if "--auto" not in argv:
        return list(MARKETS)
    now = datetime.now(timezone.utc)
    if now.weekday() >= 5:
        return []
    return [k for k, hrs in OPEN_HOURS_UTC.items() if now.hour in hrs]


def main(fetch=download_ohlcv, out=ROOT / "data.json", only=None):
    data = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "markets": {}}
    old = {}
    if out.exists():
        try:
            old = json.loads(out.read_text(encoding="utf-8")).get("markets", {})
        except Exception:  # noqa: BLE001
            pass
    only = list(MARKETS) if only is None else only
    if not only:
        print("Không có thị trường nào đang mở cửa, bỏ qua.")
        return
    for key, cfg in MARKETS.items():
        if key not in only:
            if key in old:
                data["markets"][key] = old[key]
            continue
        try:
            data["markets"][key] = build_market(key, cfg, fetch)
            print(f"{key}: {data['markets'][key]['count']} mã, ngày {data['markets'][key]['asOf']}")
        except Exception as e:  # noqa: BLE001
            print(f"{key}: lỗi {e}", file=sys.stderr)
            if key in old:                     # giữ dữ liệu cũ thay vì để trống
                data["markets"][key] = old[key]
    if not data["markets"]:
        sys.exit("Không thị trường nào có dữ liệu")
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main(only=markets_to_update(sys.argv))

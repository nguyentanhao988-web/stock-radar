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


def download_closes(tickers):
    """Giá đóng cửa đã điều chỉnh (chia tách, cổ tức), mỗi cột là một mã."""
    import yfinance as yf
    frames = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        for attempt in range(3):
            try:
                df = yf.download(chunk, period="7mo", interval="1d", auto_adjust=True,
                                 progress=False, threads=True, group_by="column")
                close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": chunk[0]})
                frames.append(close)
                break
            except Exception as e:  # noqa: BLE001
                print(f"Lỗi tải {chunk[0]}…: {e}", file=sys.stderr)
                time.sleep(5 * (attempt + 1))
        time.sleep(1)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    return out.sort_index()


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


def build_market(key, cfg, fetch=download_closes):
    universe = cfg["loader"]()
    names = dict(universe)
    bench_t, bench_name = cfg["benchmark"]
    closes = fetch([t for t, _ in universe] + [bench_t])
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
        stats[t] = row
    for p in PERIODS:
        ranked = sorted((x for x in stats.values() if x[p] is not None), key=lambda x: x[p], reverse=True)
        rankings[p] = [x["t"] for x in ranked[:TOP_N]]
        keep.update(rankings[p])

    bench = None
    if bench_t in closes and closes[bench_t].notna().sum() > 5:
        keep.add(bench_t)
        bench = {"t": bench_t, "n": bench_name}
        for p, m in PERIODS.items():
            res = period_return(closes[bench_t], m)
            bench[p] = r(res[0]) if res else None

    sub = closes[sorted(keep)].dropna(how="all")
    dates = [d.strftime("%Y-%m-%d") for d in sub.index]
    series = {t: [r(v, 4) for v in sub[t].tolist()] for t in sub.columns}

    return {
        "label": cfg["label"], "universe": cfg["universe"], "currency": cfg["currency"],
        "asOf": latest.strftime("%Y-%m-%d"), "count": len(stats),
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stocks": {t: stats[t] for t in keep if t in stats},
        "rankings": rankings, "benchmark": bench,
        "dates": dates, "series": series,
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


def main(fetch=download_closes, out=ROOT / "data.json", only=None):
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

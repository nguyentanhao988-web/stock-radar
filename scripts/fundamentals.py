"""Chấm điểm yếu tố cơ bản của doanh nghiệp (0–100) từ dữ liệu Yahoo Finance.

Chạy hằng tuần bằng .github/workflows/fundamentals.yml, ghi data/fund.json.
Mã nào lần này không lấy được thì giữ số liệu của lần trước.

Thang điểm (chỉ tính trên các chỉ số có dữ liệu, rồi quy về 100):
  Tăng trưởng doanh thu (so cùng kỳ)   25  ≥25%:25  ≥15%:20  ≥8%:14  ≥0%:7
  Tăng trưởng lợi nhuận (so cùng kỳ)   25  ≥25%:25  ≥15%:20  ≥5%:12  ≥0%:6
  ROE                                  20  ≥20%:20  ≥15%:16  ≥10%:10 ≥5%:5
  Biên lợi nhuận ròng                  10  ≥20%:10  ≥10%:7   ≥5%:4   >0:2
  Nợ / vốn chủ                         10  <50%:10  <100%:7  <200%:3
  P/E dự phóng                         10  ≤15:10   ≤25:7    ≤40:4   >40:1
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import update  # noqa: E402

OUT = update.DATA_DIR / "fund.json"


def tier(v, steps):
    for th, pts in steps:
        if v >= th:
            return pts
    return 0


def score(f):
    parts = []   # (điểm, tối đa)
    if f.get("rg") is not None:
        parts.append((tier(f["rg"], [(0.25, 25), (0.15, 20), (0.08, 14), (0, 7)]), 25))
    if f.get("eg") is not None:
        parts.append((tier(f["eg"], [(0.25, 25), (0.15, 20), (0.05, 12), (0, 6)]), 25))
    if f.get("roe") is not None:
        parts.append((tier(f["roe"], [(0.20, 20), (0.15, 16), (0.10, 10), (0.05, 5)]), 20))
    if f.get("pm") is not None:
        parts.append((tier(f["pm"], [(0.20, 10), (0.10, 7), (0.05, 4), (1e-9, 2)]), 10))
    if f.get("de") is not None:
        de = f["de"]
        parts.append((10 if de < 50 else 7 if de < 100 else 3 if de < 200 else 0, 10))
    if f.get("pe") is not None and f["pe"] > 0:
        pe = f["pe"]
        parts.append((10 if pe <= 15 else 7 if pe <= 25 else 4 if pe <= 40 else 1, 10))
    if len(parts) < 3:
        return None
    got, mx = sum(p for p, _ in parts), sum(m for _, m in parts)
    return int(round(got / mx * 100))


def num(x):
    try:
        v = float(x)
        return None if v != v else v   # bỏ NaN
    except (TypeError, ValueError):
        return None


def fetch_one(yf, t):
    info = yf.Ticker(t).info or {}
    f = {
        "rg": num(info.get("revenueGrowth")),
        "eg": num(info.get("earningsQuarterlyGrowth")) if info.get("earningsQuarterlyGrowth") is not None
        else num(info.get("earningsGrowth")),
        "roe": num(info.get("returnOnEquity")),
        "pm": num(info.get("profitMargins")),
        "de": num(info.get("debtToEquity")),
        "pe": num(info.get("forwardPE")),
        "tpe": num(info.get("trailingPE")),
        "sec": info.get("sector") or info.get("industry"),
    }
    f = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items() if v is not None}
    return f


def main():
    import yfinance as yf
    old = {}
    if OUT.exists():
        try:
            old = json.loads(OUT.read_text(encoding="utf-8")).get("f", {})
        except Exception:  # noqa: BLE001
            pass
    res, ok, fail = dict(old), 0, 0
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for key, cfg in update.MARKETS.items():
        if key == "gb":
            continue
        for t, _ in cfg["loader"]():
            for attempt in range(2):
                try:
                    f = fetch_one(yf, t)
                    if f:
                        f["sc"] = score(f)
                        f["at"] = today
                        res[t] = f
                        ok += 1
                    break
                except Exception as e:  # noqa: BLE001
                    msg = str(e)
                    if "Too Many Requests" in msg or "429" in msg:
                        time.sleep(30)
                    elif attempt:
                        fail += 1
                        print(f"{t}: {msg[:80]}", file=sys.stderr)
            time.sleep(0.3)
    print(f"Lấy được {ok} mã, lỗi {fail}")
    OUT.write_text(json.dumps({"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "f": res},
                              ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()

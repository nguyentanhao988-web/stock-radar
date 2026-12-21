"""Cổ phiếu mạnh khi thị trường chung giảm.

1. Tìm đợt giảm sâu nhất của thị trường trong 120 phiên gần nhất: đỉnh P → đáy T.
   Thị trường = chỉ số (S&P 500, Nikkei 225) hoặc trung bình cộng mọi mã nếu không có chỉ số.
2. Với từng mã, chấm 4 tiêu chí:
   - rs:    Sức mạnh tương đối – từ P đến T mã giảm ít hơn thị trường.
   - trend: Xu hướng tăng – hiện MA20 > MA50, giá trên MA50, và trong suốt đợt giảm
            giá đóng cửa không thủng MA50 quá 3%.
   - vol:   Khối lượng – trong đợt giảm, khối lượng trung bình ở các phiên giảm thấp hơn
            ở các phiên tăng (bán ra yếu).
   - rec:   Hồi phục – mã chạm đáy không muộn hơn thị trường, và từ đáy T đến nay tăng
            nhiều hơn thị trường.
   Ưu tiên cao nhất (top): rs + trend (giữ MA50) + rec.
   Ngoài đợt giảm lớn, còn đo "tỷ lệ giảm theo thị trường" (down-capture) trong 60 phiên:
   trung bình % thay đổi của mã ở các phiên thị trường giảm / trung bình % giảm của thị trường.
   < 1 nghĩa là mã giảm ít hơn; âm nghĩa là mã còn tăng khi thị trường giảm.
3. Điểm 0–100 (giảm ít hơn thị trường là quan trọng nhất):
   giảm ít hơn 50 (25 theo đợt giảm + 25 theo từng phiên giảm) + xu hướng/giữ MA50 20
   + khối lượng 10 + hồi phục 20.
4. Phiên giảm gần nhất của thị trường: % thay đổi và khối lượng của từng mã trong phiên đó.
"""
import numpy as np
import pandas as pd

LOOKBACK = 120


def market_line(closes, names, bench_t):
    """Chuỗi giá đại diện thị trường và tên của nó."""
    if bench_t and bench_t in closes and closes[bench_t].notna().sum() > LOOKBACK:
        return closes[bench_t].dropna(), "chỉ số"
    cols = [t for t in names if t in closes]
    rets = closes[cols].pct_change(fill_method=None).clip(-0.5, 0.5).mean(axis=1).fillna(0)
    return (1 + rets).cumprod(), "trung bình các mã"


def decline_window(m):
    """Đỉnh P, đáy T của đợt giảm sâu nhất trong LOOKBACK phiên."""
    w = m.iloc[-LOOKBACK:]
    dd = w / w.cummax() - 1
    T = dd.idxmin()
    P = w.loc[:T].idxmax()
    return P, T, float(w[T] / w[P] - 1), float(w.iloc[-1] / w[T] - 1)


def clamp01(x):
    return max(0.0, min(1.0, x))


def last_down_day(m):
    """Phiên gần nhất thị trường giảm: (ngày, % giảm)."""
    r = m.pct_change().dropna()
    neg = r[r < 0]
    if neg.empty:
        return None, None
    return neg.index[-1], float(neg.iloc[-1])


def score_stock(c, v, P, T, dd_m, rec_m, mret=None, D=None):
    """c, v: chuỗi giá đóng cửa/khối lượng của mã (index ngày). Trả về dict hoặc None."""
    c = c.dropna()
    if len(c) < 60 or P not in c.index or T not in c.index:
        return None
    ma20, ma50 = c.rolling(20).mean(), c.rolling(50).mean()
    last = c.iloc[-1]
    dd_s = float(c[T] / c[P] - 1)
    win = c.loc[P:]
    low_date = win.idxmin()
    rec_s = float(last / c[T] - 1)
    held = float((win / ma50.loc[P:]).min())
    # khối lượng trong đợt giảm: phiên giảm so với phiên tăng
    seg = c.loc[P:T]
    vseg = v.reindex(seg.index)
    chg = seg.diff()
    down, up = vseg[chg < 0], vseg[chg > 0]
    vol_ratio = float(down.mean() / up.mean()) if len(down) >= 3 and len(up) >= 1 and up.mean() > 0 else None

    # tỷ lệ giảm theo thị trường (60 phiên)
    dc = None
    if mret is not None:
        idx = mret.index[-60:]
        sret = c.pct_change().reindex(idx)
        mk = (mret.reindex(idx) < 0) & sret.notna()
        if mk.sum() >= 5:
            dc = float(sret[mk].mean() / mret.reindex(idx)[mk].mean())
    # phiên giảm gần nhất của thị trường
    day = None
    if D is not None and D in c.index:
        k = c.index.get_loc(D)
        if k >= 1:
            vv = v.reindex(c.index)
            base = vv.iloc[max(0, k - 50):k].mean()
            day = {"r": round(float(c.iloc[k] / c.iloc[k - 1] - 1), 4),
                   "v": None if not base or np.isnan(base) or np.isnan(vv.iloc[k]) else round(float(vv.iloc[k] / base), 2)}

    f_rs = dd_s > dd_m and (dc is None or dc < 1)
    f_trend = bool(ma20.iloc[-1] > ma50.iloc[-1] and last > ma50.iloc[-1] and held >= 0.97)
    f_vol = vol_ratio is not None and vol_ratio < 1.0
    low_first = low_date <= T
    f_rec = bool(low_first and rec_s > rec_m)

    scale = max(abs(dd_m), 0.03)
    s_rs = 25 * clamp01((dd_s - dd_m) / scale) + (25 * clamp01(1 - dc) if dc is not None else 12.5)
    s_tr = 8 * (ma20.iloc[-1] > ma50.iloc[-1]) + 12 * (last > ma50.iloc[-1] and held >= 0.97)
    s_vol = 10 if f_vol else (5 if vol_ratio is not None and vol_ratio < 1.15 else 0)
    s_rec = 10 * low_first + 10 * clamp01((rec_s - rec_m) / max(abs(rec_m), 0.03))
    return {
        "f": [int(f_rs), int(f_trend), int(f_vol), int(f_rec)],
        "top": int(f_rs and f_trend and f_rec),
        "sc": int(round(s_rs + s_tr + s_vol + s_rec)),
        "dd": round(dd_s, 4), "rec": round(rec_s, 4),
        "held": round(held - 1, 4), "volR": None if vol_ratio is None else round(vol_ratio, 2),
        "low": low_date.strftime("%Y-%m-%d"),
        "dc": None if dc is None else round(dc, 2), "day": day,
    }

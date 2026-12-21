"""Kiểm chứng (backtest) điểm đáng mua và các giai đoạn setup trên ~5 năm dữ liệu.

Mỗi tuần trong quá khứ (5 phiên một lần), tính lại điểm và giai đoạn của từng mã chỉ
bằng dữ liệu có đến ngày đó, rồi đo lợi nhuận thực tế sau 10, 20 và 60 phiên.
Ghi kết quả ra data/backtest.json. Chạy hằng tuần bằng .github/workflows/backtest.yml.

Lưu ý: dùng danh sách mã HIỆN TẠI (có thiên lệch sống sót), mua ở giá đóng cửa ngày
tín hiệu, chưa tính phí. Xu hướng 3/6 tháng xấp xỉ bằng 63/126 phiên.
"""
import json
import warnings
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import update  # noqa: E402
import vcp  # noqa: E402

HORIZONS = [10, 20, 60]
BUCKETS = [(0, 45, "Dưới 45"), (45, 60, "45–59"), (60, 75, "60–74"), (75, 90, "75–89"), (90, 101, "90+")]
STEP = 5          # lấy mẫu mỗi 5 phiên để giảm trùng lặp
TOP_N = 10        # danh mục thử: 10 mã điểm cao nhất, đổi mỗi 20 phiên


def rsi_df(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def compute(o, h, l, c, v, small):
    """Trả về (điểm, giai đoạn) dạng DataFrame ngày × mã, theo đúng công thức của update.py."""
    T, N = c.shape
    ma20, ma50, ma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    r = rsi_df(c)
    ret3, ret6 = c / c.shift(63) - 1, c / c.shift(126) - 1

    above = (c > ma50) & (c > ma200)
    trend = (ret3 > 0) | (ret6 > 0)

    # cửa sổ 20 phiên: vị trí đỉnh, đáy sau đỉnh
    C, L = c.to_numpy(), l.to_numpy()
    V = v.fillna(0).to_numpy()
    wc = sliding_window_view(np.nan_to_num(C, nan=-np.inf), 20, axis=0)   # (T-19, N, 20)
    pp = wc.argmax(axis=-1)                                                   # vị trí đỉnh
    peak = np.take_along_axis(wc, pp[..., None], -1)[..., 0]
    wl = sliding_window_view(np.nan_to_num(L, nan=np.inf), 20, axis=0)
    idx = np.arange(20)
    wl_after = np.where(idx >= pp[..., None], wl, np.inf)
    lp = wl_after.argmin(axis=-1)
    lowmin = np.take_along_axis(wl_after, lp[..., None], -1)[..., 0]

    def pad(a, fill=np.nan):
        out = np.full((T, N), fill, dtype=float)
        out[19:] = a
        return out

    peak, pp_f, lp_f, lowmin = pad(peak), pad(pp), pad(lp), pad(lowmin)
    peak[~np.isfinite(peak)] = np.nan
    lowmin[~np.isfinite(lowmin)] = np.nan
    drop = 1 - lowmin / peak
    drop_now = 1 - C / peak

    # khối lượng: nhịp chỉnh (sau đỉnh → đáy) so với 20 phiên trước đỉnh
    cs0 = np.vstack([np.zeros((1, N)), np.cumsum(V, axis=0)])
    t_idx = np.arange(T)[:, None]
    ok = ~np.isnan(pp_f)
    pa = np.where(ok, t_idx - 19 + np.nan_to_num(pp_f), 0).astype(int)
    la = np.where(ok, t_idx - 19 + np.nan_to_num(lp_f), 0).astype(int)
    seg_len = la - pa
    seg_sum = np.take_along_axis(cs0, np.clip(la + 1, 0, T), 0) - np.take_along_axis(cs0, np.clip(pa + 1, 0, T), 0)
    b0 = np.clip(pa - 19, 0, T)
    base_sum = np.take_along_axis(cs0, np.clip(pa + 1, 0, T), 0) - np.take_along_axis(cs0, b0, 0)
    base_len = np.clip(pa + 1, 0, T) - b0
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = (seg_sum / np.maximum(seg_len, 1)) / (base_sum / np.maximum(base_len, 1))
    vol_ratio[(seg_len < 1) | ~ok | (base_sum <= 0)] = np.nan
    f_volume = (seg_len >= 2) & (vol_ratio < 0.85)

    touch_day = ((l <= ma20 * 1.015) & (c >= ma20 * 0.97)) | ((l <= ma50 * 1.015) & (c >= ma50 * 0.97))
    touch5 = touch_day.astype(float).rolling(5).max().fillna(0).astype(bool).to_numpy()
    f_pull = touch5 & (drop >= 0.03) & (pp_f < 19)

    rmin = r.rolling(10).min()
    f_rsi = ((rmin <= 40) & (r >= rmin + 5) & (r > r.shift())).to_numpy()

    body, rng = (c - o).abs(), h - l
    green = (c > o) & (rng > 0)
    brk = c > h.shift()
    engulf = (c.shift() < o.shift()) & (o <= c.shift()) & (c >= o.shift())
    hammer = ((np.minimum(o, c) - l) >= 2 * body) & ((h - c) <= rng / 3)
    sig = green & (brk | engulf | hammer)
    f_rev = (sig | sig.shift(fill_value=False)).to_numpy()

    A, TR = above.to_numpy(), trend.to_numpy()
    M20, M50, M200 = ma20.to_numpy(), ma50.to_numpy(), ma200.to_numpy()
    up = A & TR
    with np.errstate(invalid="ignore"):
        near = ((C / M20 - 1 >= -0.015) & (C / M20 - 1 <= 0.03)) | ((C / M50 - 1 >= -0.015) & (C / M50 - 1 <= 0.03))
        invalid = (M50 > M200) & (drop >= 0.05) & ((C < M50 * 0.97) | (C < M200))
    peak_age = 19 - pp_f
    confirmed = ~invalid & up & f_pull & f_rev & (f_rsi | f_volume)
    setup = ~invalid & ~confirmed & up & f_pull & (f_rsi | f_volume)
    near_s = ~invalid & ~confirmed & ~setup & up & (drop_now >= 0.03) & near
    early = ~invalid & ~confirmed & ~setup & ~near_s & up & (drop_now >= 0.03) & (drop_now <= 0.10) & (peak_age <= 10)
    stage = np.full((T, N), "", dtype=object)
    for name, mask in (("early", early), ("near", near_s), ("setup", setup), ("confirmed", confirmed), ("invalid", invalid)):
        stage[mask] = name

    # ---- điểm 0–100 ----
    if small:
        r3 = np.clip((ret3.to_numpy() + 0.05) / 0.30, 0, 1)
        r6 = np.clip((ret6.to_numpy() + 0.10) / 0.50, 0, 1)
    else:
        r3 = ret3.rank(axis=1, pct=True).to_numpy()
        r6 = ret6.rank(axis=1, pct=True).to_numpy()
    r3, r6 = np.nan_to_num(r3), np.nan_to_num(r6)
    with np.errstate(invalid="ignore"):
        s_trend = 10 * (C > M200) + 5 * (C > M50) + 5 * (M50 > M200) + 10 * r6
        s_mom = 15 * r3
        d20 = np.where(C >= M20 * 0.985, C / M20 - 1, np.inf)
        d50 = np.where(C >= M50 * 0.985, C / M50 - 1, np.inf)
        d = np.minimum(d20, d50)
        s_pull = np.where(np.isinf(d), 0, np.where(d <= 0.03, 20, np.maximum(0, 20 - (d - 0.03) * 250)))
        s_vol = np.where(np.isnan(vol_ratio), 3, np.clip((1.1 - vol_ratio) / 0.4 * 10, 0, 10))
        R = r.to_numpy()
        s_rsi = np.select([(R >= 40) & (R <= 60), (R > 60) & (R <= 70), (R >= 30) & (R < 40), R < 30], [10, 6, 5, 2], 0) + 5 * f_rsi
        s_rev = 10 * f_rev
        score = s_trend + s_mom + s_pull + s_vol + s_rsi + s_rev
        score = np.where(invalid, np.minimum(score, 25), np.where(C < M200, np.minimum(score, 40), score))
    # ---- SEPA Trend Template (8 tiêu chí) ----
    ma150 = c.rolling(150).mean().to_numpy()
    M200p = ma200.shift(22).to_numpy()
    low52, high52 = c.rolling(252).min().to_numpy(), c.rolling(252).max().to_numpy()
    roc = lambda n: (c / c.shift(n) - 1)  # noqa: E731
    rs_raw = 2 * roc(63) + roc(126) + roc(189) + roc(252)
    rs_ok = (rs_raw > 0).to_numpy() if small else (rs_raw.rank(axis=1, pct=True) * 98 + 1 >= 70).to_numpy()
    with np.errstate(invalid="ignore"):
        sepa = ((C > ma150) & (C > M200) & (ma150 > M200) & (M200 > M200p) & (M50 > ma150) & (M50 > M200)
                & (C > M50) & (C >= low52 * 1.30) & (C >= high52 * 0.75) & rs_ok & ~np.isnan(high52))
    valid = ~np.isnan(M200) & ~np.isnan(C) & ~np.isnan(R)
    score = np.where(valid, np.round(score), np.nan)
    stage = np.where(valid, stage, "")
    sepa = np.where(valid, sepa, False)
    return (pd.DataFrame(score, index=c.index, columns=c.columns), pd.DataFrame(stage, index=c.index, columns=c.columns),
            pd.DataFrame(sepa, index=c.index, columns=c.columns))


def summarize(fwd, excess):
    """fwd, excess: mảng 1 chiều lợi nhuận tương lai của các mẫu."""
    m = ~np.isnan(fwd)
    f, e = fwd[m], excess[m]
    if len(f) < 5:
        return {"n": int(len(f))}
    return {"n": int(len(f)), "win": round(float((f > 0).mean()), 4), "avg": round(float(f.mean()), 4),
            "med": round(float(np.median(f)), 4), "p10": round(float(np.percentile(f, 10)), 4),
            "ex": round(float(np.nanmean(e)), 4), "beat": round(float((e > 0).mean()), 4)}


def market_samples(c, score, stage, sepa, hlv=None):
    """Các mẫu (mỗi 5 phiên) gồm điểm, giai đoạn, lợi nhuận tương lai và vượt trội so với trung bình thị trường."""
    T = len(c)
    first = int(np.argmax(score.notna().sum(axis=1).to_numpy() > 0))
    rows = np.arange(first, T, STEP)
    out = {"score": [], "stage": [], "sepa": [], "vcp": []}
    for hzn in HORIZONS:
        out[f"f{hzn}"], out[f"e{hzn}"] = [], []
    fwd = {hzn: (c.shift(-hzn) / c - 1).to_numpy() for hzn in HORIZONS}
    mkt = {hzn: np.nanmean(fwd[hzn], axis=1) for hzn in HORIZONS}
    S, G, SP = score.to_numpy(), stage.to_numpy(), sepa.to_numpy()
    for i in rows:
        ok = ~np.isnan(S[i])
        out["score"].append(S[i][ok])
        out["stage"].append(G[i][ok])
        out["sepa"].append(SP[i][ok].astype(bool))
        vs = np.full(int(ok.sum()), "", dtype=object)
        if hlv is not None:   # VCP chỉ xét mã đạt SEPA 8/8 tại ngày đó
            H_, L_, V_ = hlv
            Cn = c.to_numpy()
            for k, j in enumerate(np.where(ok)[0]):
                if SP[i][j]:
                    a0 = max(0, i - 160)
                    hh, ll, cc, vv = H_[a0:i + 1, j], L_[a0:i + 1, j], Cn[a0:i + 1, j], V_[a0:i + 1, j]
                    m_ = ~(np.isnan(hh) | np.isnan(ll) | np.isnan(cc) | np.isnan(vv))
                    res = vcp.detect(hh[m_], ll[m_], cc[m_], vv[m_])
                    if res:
                        vs[k] = res["st"]
        out["vcp"].append(vs)
        for hzn in HORIZONS:
            out[f"f{hzn}"].append(fwd[hzn][i][ok])
            out[f"e{hzn}"].append(fwd[hzn][i][ok] - mkt[hzn][i])
    res = {k: np.concatenate(v) if v else np.array([]) for k, v in out.items()}
    span = [c.index[first].strftime("%Y-%m-%d"), c.index[-1].strftime("%Y-%m-%d")]
    return res, span


def tables(s):
    buckets = []
    for lo, hi, label in BUCKETS:
        m = (s["score"] >= lo) & (s["score"] < hi)
        buckets.append({"label": label, **{str(hz): summarize(s[f"f{hz}"][m], s[f"e{hz}"][m]) for hz in HORIZONS}})
    stages = []
    for k in update.STAGES + [""]:
        m = s["stage"] == k
        stages.append({"key": k or "none", **{str(hz): summarize(s[f"f{hz}"][m], s[f"e{hz}"][m]) for hz in HORIZONS}})
    base = {str(hz): summarize(s[f"f{hz}"], s[f"e{hz}"]) for hz in HORIZONS}
    m = s["sepa"].astype(bool)
    sepa = {str(hz): summarize(s[f"f{hz}"][m], s[f"e{hz}"][m]) for hz in HORIZONS}
    vcps = {}
    for k in ("buy", "near", "forming"):
        mk = s["vcp"] == k
        vcps[k] = {str(hz): summarize(s[f"f{hz}"][mk], s[f"e{hz}"][mk]) for hz in HORIZONS}
    return {"buckets": buckets, "stages": stages, "all": base, "sepa": sepa, "vcp": vcps}


def equity(c, score):
    """Danh mục thử: mỗi 20 phiên mua đều 10 mã điểm cao nhất, so với mua đều cả thị trường."""
    S = score.to_numpy()
    C = c.to_numpy()
    first = int(np.argmax(~np.isnan(S).all(axis=1)))
    dates, top, mkt = [], [1.0], [1.0]
    i = first
    dates.append(c.index[i].strftime("%Y-%m-%d"))
    while i + 20 < len(c):
        ret = C[i + 20] / C[i] - 1
        ok = ~np.isnan(S[i]) & ~np.isnan(ret)
        if ok.sum() >= TOP_N:
            sel = np.argsort(-np.where(ok, S[i], -1))[:TOP_N]
            top.append(top[-1] * (1 + float(np.mean(ret[sel]))))
            mkt.append(mkt[-1] * (1 + float(np.nanmean(ret[ok]))))
        else:
            top.append(top[-1])
            mkt.append(mkt[-1])
        i += 20
        dates.append(c.index[i].strftime("%Y-%m-%d"))
    yrs = max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 0.1)
    cagr = lambda x: round(float(x[-1] ** (1 / yrs) - 1), 4)  # noqa: E731
    dd = lambda x: round(float(np.min(np.array(x) / np.maximum.accumulate(x) - 1)), 4)  # noqa: E731
    return {"dates": dates, "top": [round(x, 4) for x in top], "mkt": [round(x, 4) for x in mkt],
            "cagrTop": cagr(top), "cagrMkt": cagr(mkt), "ddTop": dd(top), "ddMkt": dd(mkt)}


def main(fetch=None, out=update.DATA_DIR / "backtest.json"):
    fetch = fetch or (lambda t: update.download_ohlcv(t, period="6y"))
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "horizons": HORIZONS, "markets": {}}
    pooled = []
    for key, cfg in update.MARKETS.items():
        try:
            universe = cfg["loader"]()
            data = fetch([t for t, _ in universe])
            cols = [t for t, _ in universe if t in data["Close"]]
            o, h, l, c, v = (data[f][cols] for f in update.FIELDS)
            if key == "gb":   # vàng nghỉ cuối tuần, BTC thì không: tính riêng từng tài sản theo phiên của nó
                parts = []
                for t in cols:
                    df = pd.concat([x[[t]] for x in (o, h, l, c, v)], axis=1, keys=update.FIELDS).dropna()
                    df.columns = update.FIELDS
                    parts.append(compute(*(df[[f]].rename(columns={f: t}) for f in update.FIELDS), small=True))
                score = pd.concat([p_[0] for p_ in parts], axis=1).reindex(c.index)
                stage = pd.concat([p_[1] for p_ in parts], axis=1).reindex(c.index).fillna("")
                sepa = pd.concat([p_[2] for p_ in parts], axis=1).reindex(c.index).fillna(False)
            else:
                score, stage, sepa = compute(o, h, l, c, v, small=len(cols) < 10)
            s, span = market_samples(c, score, stage, sepa, (h.to_numpy(), l.to_numpy(), v.to_numpy()))
            entry = {"label": cfg["label"], "span": span, "assets": len(cols), "samples": int(len(s["score"])), **tables(s)}
            if len(cols) >= TOP_N * 2:
                entry["equity"] = equity(c, score)
            result["markets"][key] = entry
            if key != "gb":
                pooled.append(s)
            print(f"{key}: {len(cols)} mã, {len(s['score'])} mẫu, {span[0]}→{span[1]}")
        except Exception as e:  # noqa: BLE001
            print(f"{key}: lỗi {e}", file=sys.stderr)
    if pooled:
        s = {k: np.concatenate([p[k] for p in pooled]) for k in pooled[0]}
        result["markets"]["all"] = {"label": "Cổ phiếu (Mỹ + Nhật + VN)", "samples": int(len(s["score"])), **tables(s)}
    if not result["markets"]:
        sys.exit("Không có kết quả backtest")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()

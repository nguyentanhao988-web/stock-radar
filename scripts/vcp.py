"""Nhận diện mẫu hình VCP (Volatility Contraction Pattern) của Mark Minervini.

Cách làm (xấp xỉ bằng máy, không thay được mắt người):
1. Nền giá bắt đầu từ đỉnh cao nhất trong ~100 phiên (bỏ 5 phiên gần nhất), dài ≥ 15 phiên.
2. Tìm các nhịp giảm trong nền bằng zigzag ngưỡng 3,5% (đỉnh → đáy).
3. VCP hợp lệ khi: có ≥ 2 nhịp, mỗi nhịp nông hơn nhịp trước, nhịp đầu 8–50%,
   nhịp cuối ≤ 12%, các đỉnh sau không vượt đỉnh nền quá 2%, giá chưa thủng đáy nhịp cuối,
   và khối lượng 10 phiên gần nhất < 80% khối lượng trung bình 50 phiên (cạn cung).
4. Pivot (điểm mua) = đỉnh của nhịp co hẹp cuối cùng.
Trạng thái:
  buy     – đóng cửa vượt pivot trong 3 phiên gần nhất, khối lượng phiên vượt ≥ 1,2 lần
            trung bình 50 phiên, và giá chưa cách pivot quá 5%
  near    – giá dưới pivot không quá 5%
  forming – giá dưới pivot 5–10%
"""
import numpy as np

TH = 0.035


def zigzag(h, l, th=TH):
    """Các điểm xoay (chỉ số, giá, 'P' đỉnh / 'T' đáy), bắt đầu bằng đỉnh tại vị trí 0.
    Điểm cuối có thể là đỉnh/đáy tạm (chưa xác nhận)."""
    piv = [[0, h[0], "P"]]
    mode = "down"
    tr = None
    pk = None
    for i in range(1, len(h)):
        if mode == "down":
            if h[i] > piv[-1][1]:      # đỉnh mới trước khi xác nhận đáy: dời đỉnh
                piv[-1] = [i, h[i], "P"]
                tr = None
                continue
            if tr is None or l[i] < tr[1]:
                tr = [i, l[i], "T"]
            if h[i] >= tr[1] * (1 + th) and i > tr[0]:
                piv.append(tr)
                mode, tr, pk = "up", None, [i, h[i], "P"]
        else:
            if h[i] > pk[1]:
                pk = [i, h[i], "P"]
            if l[i] <= pk[1] * (1 - th) and i > pk[0]:
                piv.append(pk)
                mode, pk, tr = "down", None, [i, l[i], "T"]
    tail = tr if mode == "down" else pk
    if tail is not None:
        piv.append(tail + ["tmp"])
    return piv, mode


def detect(h, l, c, v):
    """h, l, c, v: mảng numpy giá cao/thấp/đóng cửa/khối lượng, phần tử cuối là hôm nay.
    Trả về dict thông tin VCP hoặc None."""
    n = len(c)
    if n < 60:
        return None
    look = min(100, n - 5)
    seg_h = h[n - look: n - 5]
    if not len(seg_h) or np.isnan(seg_h).all():
        return None
    b0 = n - look + int(np.nanargmax(seg_h))
    if n - b0 < 15:
        return None
    H, L, C, V = h[b0:], l[b0:], c[b0:], v[b0:]
    if np.isnan(H).any() or np.isnan(L).any():
        return None
    piv, mode = zigzag(H, L)
    base_high = H[0]
    # cặp (đỉnh → đáy kế tiếp)
    depths, peaks, troughs = [], [], []
    for a, b in zip(piv, piv[1:]):
        if a[2] == "P" and b[2] == "T":
            depths.append(1 - b[1] / a[1])
            peaks.append(a)
            troughs.append(b)
    if len(depths) < 2:
        return None
    ok = (all(d2 < d1 for d1, d2 in zip(depths, depths[1:]))
          and 0.08 <= depths[0] <= 0.50 and depths[-1] <= 0.12
          and all(p[1] <= base_high * 1.02 for p in peaks))
    if not ok:
        return None
    last_trough = troughs[-1][1]
    pivot = peaks[-1][1]
    pivot_i = peaks[-1][0]
    last = C[-1]
    if last < last_trough:
        return None
    vol50 = np.nanmean(v[-50:])
    vol10 = np.nanmean(v[-10:])
    dry = float(vol10 / vol50) if vol50 > 0 else None
    # điểm vượt pivot: phiên đầu tiên sau đỉnh nhịp cuối đóng cửa trên pivot
    above = np.where(C[pivot_i + 1:] > pivot)[0]
    bo_days, bo_vol = None, None
    if len(above):
        bi = pivot_i + 1 + int(above[0])
        bo_days = len(C) - 1 - bi
        g = b0 + bi
        avg = np.nanmean(v[max(0, g - 50):g]) if g > 0 else np.nan
        bo_vol = float(v[g] / avg) if avg and avg > 0 else None
    dist = float(last / pivot - 1)
    if bo_days is not None and bo_days <= 2 and 0 < dist <= 0.05 and (bo_vol or 0) >= 1.2:
        status = "buy"
    elif bo_days is None and -0.05 <= dist <= 0:
        status = "near"
    elif bo_days is None and -0.10 <= dist < -0.05:
        status = "forming"
    else:
        return None
    if status != "buy" and (dry is None or dry >= 0.80):
        return None            # chưa cạn cung thì chưa coi là VCP đẹp
    return {"st": status, "pivot": round(float(pivot), 4), "dist": round(dist, 4),
            "depths": [round(float(d), 4) for d in depths], "dry": None if dry is None else round(dry, 2),
            "boVol": None if bo_vol is None else round(bo_vol, 2), "boDays": bo_days,
            "baseLen": int(n - b0), "stop": round(float(last_trough), 4)}


def base_info(h, l, c, dates, look_max=100, min_len=10):
    """Nền giá gần nhất để vẽ lên biểu đồ (dùng cho mọi mã, không chỉ VCP).
    Nền bắt đầu ở đỉnh cao nhất trong ~100 phiên (bỏ 5 phiên gần nhất).
    Trả về ngày bắt đầu, đỉnh/đáy nền, các điểm zigzag (ngày, giá, P/T),
    độ sâu từng nhịp và nền có đang co hẹp dần hay không."""
    n = len(c)
    if n < 40:
        return None
    look = min(look_max, n - 5)
    seg = h[n - look: n - 5]
    if not len(seg) or np.isnan(seg).all():
        return None
    b0 = n - look + int(np.nanargmax(seg))
    if n - b0 < min_len:
        return None
    H, L = h[b0:], l[b0:]
    if np.isnan(H).any() or np.isnan(L).any():
        return None
    piv, _ = zigzag(H, L)
    depths = []
    for a, b in zip(piv, piv[1:]):
        if a[2] == "P" and b[2] == "T":
            depths.append(round(float(1 - b[1] / a[1]), 4))
    top, bot = float(H[0]), float(np.min(L))
    fmt = lambda i: dates[b0 + i].strftime("%Y-%m-%d")  # noqa: E731
    return {
        "d0": fmt(0), "top": round(top, 4), "bot": round(bot, 4),
        "depth": round(1 - bot / top, 4), "len": int(n - b0),
        "piv": [[fmt(p[0]), round(float(p[1]), 4), p[2]] for p in piv],
        "depths": depths,
        "contract": bool(len(depths) >= 2 and all(d2 < d1 for d1, d2 in zip(depths, depths[1:]))),
        "above": bool(c[-1] > top),
    }

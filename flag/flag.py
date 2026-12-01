"""
깃발(플래그) · 하이 타이트 플래그 스캐너 — 일봉 + 주봉
S&P 500 + 관심종목 + ETF

모양
  깃대(pole) : 짧은 기간에 크게 오른 구간
  깃발(flag) : 깃대 꼭대기 근처에서 좁게 옆으로/살짝 아래로 쉬는 구간 (거래량이 줄어듦)
  돌파       : 깃발 윗선(최근 박스 고점)을 거래량 실어 뚫음

판정 (일봉 / 주봉 각각 따로 계산, 숫자는 아래 설정)
  1) 깃대 꼭대기 = 최근 깃발 기간 안의 가장 높은 종가. 그 뒤로 더 높은 종가가 없어야 함 (오늘·어제 돌파는 예외)
  2) 깃대 = 꼭대기 전 정해진 기간 안의 최저가 → 꼭대기 상승률이 기준 이상
  3) 깃발 깊이 = 꼭대기 종가 대비 깃발 중 최저 종가 하락폭이 기준 이하, 깃대의 절반 넘게 되돌리지 않음
  4) 깃발이 좁아짐 = 최근 몇 봉의 고저 폭 ÷ 깃대 높이가 기준 이하
  5) 깃발 거래량 ÷ 깃대 거래량 = 1 이하 (쉬는 동안 거래가 줄어듦)

단계
  🚀 돌파      : 최근 2봉 안에 깃발 윗선 위로 마감 + 거래량 평소 1.3배 이상, 윗선 위 8% 이내
  🏁 깃발 형성 : 아직 안 뚫었고, 현재가가 깃발 윗선 아래 8% 안

표시
  ⭐HTF : 하이 타이트 플래그 (깃대 +90% 이상을 8주 안에, 깃발 깊이 20% 이하)
  NR7   : 오늘(이번 주) 고저 폭이 최근 7봉 중 가장 좁음 → 터지기 직전 신호로 많이 봄
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import patternkit as K

# ───────────── 설정 (여기만 고치면 됩니다) ─────────────
DAILY = {
    "name": "일봉",
    "POLE_MAX": 40,        # 깃대 최대 길이(봉) — 약 8주
    "MIN_POLE": 30.0,      # 깃대 최소 상승률 %
    "FLAG_MIN": 5,         # 깃발 최소 길이(봉)
    "FLAG_MAX": 40,        # 깃발 최대 길이(봉)
    "MAX_DEPTH": 35.0,     # 깃발 최대 깊이 % (꼭대기 종가 대비 최저 종가)
    "CEIL_BARS": 10,       # 깃발 윗선 = 최근 이 봉 수의 최고가
    "TIGHT": 0.50,         # 최근 CEIL_BARS봉 고저 폭 ÷ 깃대 높이 최대
    "VOL_AVG": 50,         # 돌파 거래량 비교 평균 기간(봉)
    "HTF_BARS": 40,        # HTF 깃대 최대 길이(봉) = 8주
}
WEEKLY = {
    "name": "주봉",
    "POLE_MAX": 12,        # 깃대 최대 길이(주)
    "MIN_POLE": 40.0,
    "FLAG_MIN": 2,
    "FLAG_MAX": 12,
    "MAX_DEPTH": 35.0,
    "CEIL_BARS": 4,
    "TIGHT": 0.50,
    "VOL_AVG": 10,
    "HTF_BARS": 8,
}
MAX_FLAG_VOL = 1.0         # 깃발 평균 거래량 ÷ 깃대 평균 거래량 최대 (1 = 깃대보다 적어야 함)
MAX_RETRACE = 0.6          # 깃대 되돌림 최대 비율 (0.6 = 깃대의 60%)
TOP_TOL = 6.0              # 깃대 끝 = 꼭대기 종가의 이 % 안에 처음 들어온 봉 (깃발이 살짝 올라가도 인정)
HTF_GAIN = 90.0            # HTF: 깃대 상승률 최소 %
HTF_DEPTH = 20.0           # HTF: 깃발 깊이 최대 %
BO_BARS = 2                # 최근 몇 봉 안의 돌파만
BO_VOL_MIN = 1.3           # 돌파 봉 거래량 ÷ 평균 최소
BO_MAX_ABOVE = 8.0         # 돌파 후 윗선 위 이 % 넘게 간 건 제외
NEAR_PCT = 8.0             # 형성 중: 윗선 아래 이 % 안
SHOW_FORMING = True        # 형성 중 목록 보내기
IMG_BO = 6                 # 돌파 그림 최대 (일봉·주봉 각각)
IMG_FORM = 3               # 형성 중 그림 최대 (일봉·주봉 각각)
REALERT_BO = 10            # 같은 돌파 재알림 금지(일)
REALERT_FORM = 5           # 같은 종목 형성 중 재알림 금지(일)
# ──────────────────────────────────────────────────────

ROOT = Path(__file__).parent
STATE = ROOT / "state"
STATE.mkdir(exist_ok=True)


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    """주봉. 거래량은 그 주의 '하루 평균'으로 둠 → 이번 주가 덜 끝났어도 평소 주와 공정하게 비교"""
    w = df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "mean"})
    return w.dropna(subset=["Open", "High", "Low", "Close"])


def find_flag(df: pd.DataFrame, P: dict):
    """깃발 찾기. 맞으면 (정보, ""), 아니면 (None, 이유)"""
    o, h, l, c, v = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(c)
    if n < P["POLE_MAX"] + P["FLAG_MAX"] + 5:
        return None, "기간 부족"
    # 1) 깃대 꼭대기: 최근 FLAG_MAX봉 ~ FLAG_MIN봉 전 사이의 최고 종가
    # 깃발이 옆으로 살짝 올라가며 쉬는 경우(CROX형)도 잡도록: 꼭대기 = 깃발 기간 최고 종가,
    # 깃대 끝 = 그 꼭대기의 TOP_TOL% 안에 처음 도달한 봉
    lo_i, hi_i = n - 1 - P["FLAG_MAX"], n - BO_BARS
    top = float(c[lo_i:hi_i].max())
    cand = np.where(c[lo_i:n - P["FLAG_MIN"]] >= top * (1 - TOP_TOL / 100))[0]
    if not len(cand):
        return None, f"꼭대기 근처 도달 후 {P['FLAG_MIN']}봉 이상 쉰 구간 없음 (막 오르는 중)"
    p = lo_i + int(cand[0])
    if c[max(0, p - P["POLE_MAX"]):p].max(initial=0) > top:
        return None, "깃발 기간 전에 더 높은 고점이 있음 (하락 중)"
    # 2) 깃대
    s = max(0, p - P["POLE_MAX"])
    li = s + int(l[s:p + 1].argmin())
    low = l[li]
    gain = (top / low - 1) * 100
    if gain < P["MIN_POLE"]:
        return None, f"깃대 상승 {gain:.0f}% (기준 {P['MIN_POLE']:g}% 미만)"
    if p - li < 1:
        return None, "깃대가 너무 짧음"
    # 3) 깃발 깊이·되돌림
    fl = c[p + 1:]
    fmin = float(fl.min()) if len(fl) else top
    depth = (top - fmin) / top * 100
    if depth > P["MAX_DEPTH"]:
        return None, f"깃발이 너무 깊음 ({depth:.0f}% > {P['MAX_DEPTH']:g}%)"
    if (top - fmin) > (top - low) * MAX_RETRACE:
        return None, f"깃대를 {MAX_RETRACE * 100:.0f}% 넘게 되돌림"
    # 4) 좁아짐 (돌파 봉은 빼고 계산)
    end = n - 1
    bo_i = None
    cb = P["CEIL_BARS"]
    for i in range(max(p + 2, n - BO_BARS), n):           # 돌파 봉 찾기: 그 전 CEIL_BARS봉 최고가 위로 마감
        ceil_i = h[max(p + 1, i - cb):i].max()
        if c[i] > ceil_i:
            bo_i = i
            break
    base_end = bo_i if bo_i is not None else n
    seg_h, seg_l = h[max(p + 1, base_end - cb):base_end], l[max(p + 1, base_end - cb):base_end]
    if len(seg_h) < 2:
        return None, "깃발 봉 수 부족"
    ceil = float(seg_h.max())
    tight = (seg_h.max() - seg_l.min()) / (top - low)
    if tight > P["TIGHT"]:
        return None, f"깃발이 넓음 (최근 {cb}봉 폭 = 깃대의 {tight * 100:.0f}% > {P['TIGHT'] * 100:.0f}%)"
    # 5) 거래량 감소
    pole_vol = v[li:p + 1].mean()
    flag_vol = v[p + 1:base_end].mean() if base_end > p + 1 else pole_vol
    vratio = flag_vol / pole_vol if pole_vol else 9.9
    if vratio > MAX_FLAG_VOL:
        return None, f"깃발 거래량이 깃대보다 많음 ({vratio:.2f}배)"
    avg = v[max(0, n - 1 - P["VOL_AVG"]):n - 1].mean()
    last = float(c[-1])
    flag_len = n - 1 - p
    htf = gain >= HTF_GAIN and (p - li) <= P["HTF_BARS"] and depth <= HTF_DEPTH
    rng = h - l
    nr7 = bool(rng[-1] <= rng[-7:].min())
    info = {"top": float(top), "top_i": p, "low": float(low), "low_i": li, "gain": gain, "pole_bars": p - li,
            "flag_bars": flag_len, "depth": depth, "ceil": ceil, "tight": tight * 100, "vratio": vratio,
            "htf": htf, "nr7": nr7, "weak": False, "close": last, "pos": (last / ceil - 1) * 100, "df": df, "tf": P["name"]}
    if bo_i is not None:
        bvol = v[bo_i] / avg if avg else 0
        if bvol < BO_VOL_MIN:                              # 거래량 없는 돌파 → 돌파로 치지 않고 '형성 중'에 '약돌파'로 표시
            info.update(stage="형성", vol=bvol, weak=True)
            return info, ""
        if info["pos"] > BO_MAX_ABOVE:
            return None, f"돌파 후 이미 윗선 위 {info['pos']:.0f}%"
        if last < ceil:
            return None, "돌파했다가 다시 윗선 아래로"
        info.update(stage="돌파", bo_i=bo_i, vol=bvol, ago=n - 1 - bo_i)
        return info, ""
    if info["pos"] < -NEAR_PCT:
        return None, f"깃발은 맞지만 윗선까지 {info['pos']:.0f}% (기준 -{NEAR_PCT:g}% 안)"
    info.update(stage="형성", vol=v[-1] / avg if avg else 0)
    return info, ""


# ───────────── 디스코드 ─────────────
def table(title: str, rows: list[dict], unit: str):
    head = (K.fit("TICKER", 7) + K.fit("표시", 9) + K.fit("윗선", 9, True) + K.fit("종가", 9, True)
            + K.fit("거리%", 7, True) + K.fit("깃대%", 7, True) + K.fit(f"깃대{unit}", 7, True) + K.fit(f"깃발{unit}", 7, True)
            + K.fit("깊이", 5, True) + K.fit("폭%", 5, True) + K.fit("깃발량", 7, True) + K.fit("거래량", 7, True) + "  이름")
    lines = []
    for r in rows:
        tag = ("⭐" if r["htf"] else "") + ("약돌파" if r.get("weak") else ("NR7" if r["nr7"] else ""))
        lines.append(K.fit(r["t"], 7) + K.fit(tag or "-", 9) + K.fit(K.px(r["ceil"]), 9, True) + K.fit(K.px(r["close"]), 9, True)
                     + K.fit(f"{r['pos']:+.1f}", 7, True) + K.fit(f"{r['gain']:.0f}", 7, True)
                     + K.fit(str(r["pole_bars"]), 7, True) + K.fit(str(r["flag_bars"]), 7, True)
                     + K.fit(f"{r['depth']:.0f}", 5, True) + K.fit(f"{r['tight']:.0f}", 5, True)
                     + K.fit(f"{r['vratio']:.2f}", 7, True) + K.fit(f"{r['vol']:.1f}x", 7, True) + "  " + r["name"][:18])
    K.send_lines(title, head, lines)


def picture(r: dict):
    import charts
    df = r["df"]
    start = max(0, r["low_i"] - 15)
    unit = "봉" if r["tf"] == "일봉" else "주"
    marks = [{"i": r["low_i"], "v": r["low"], "text": "깃대 시작", "color": charts.GREEN},
             {"i": r["top_i"], "v": float(df["High"].iloc[r["top_i"]]), "text": "꼭대기", "color": charts.YELLOW, "below": False}]
    if r["stage"] == "돌파":
        marks.append({"i": r["bo_i"], "v": float(df["High"].iloc[r["bo_i"]]), "text": "돌파", "color": charts.BLUE, "below": False})
    hl = [{"v": r["ceil"], "color": charts.RED, "ls": "--", "label": f"깃발 윗선 {K.px(r['ceil'])}"}]
    tags = ("⭐ 하이 타이트 플래그 · " if r["htf"] else "") + ("NR7 · " if r["nr7"] else "")
    title = f"{r['t']} {r['name'][:20]} · {r['tf']} 깃발 {'돌파' if r['stage'] == '돌파' else '형성 중'}"
    sub = (f"{tags}깃대 +{r['gain']:.0f}% ({r['pole_bars']}{unit}) · 깃발 {r['flag_bars']}{unit}, 깊이 {r['depth']:.0f}% · "
           f"윗선까지 {r['pos']:+.1f}% · 깃발 거래량 = 깃대의 {r['vratio'] * 100:.0f}%")
    fig = K.candle_chart(df, start, title.replace("⭐", ""), sub.replace("⭐ ", ""), marks=marks, hlines=hl)
    ax = fig.axes[0]
    ema = df["Close"].ewm(span=21 if r["tf"] == "일봉" else 10, adjust=False).mean().to_numpy(float)[start:]
    ax.plot(np.arange(len(ema)), ema, color=charts.BLUE, lw=1.3, label="21일 EMA" if r["tf"] == "일봉" else "10주 EMA")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor=charts.BG, edgecolor="none", framealpha=0.8,
              labelcolor=charts.TEXT, fontsize=8)
    charts.send(fig, filename=f"{r['t']}_{'d' if r['tf'] == '일봉' else 'w'}_flag.png")


def safe_pic(r):
    try:
        picture(r)
    except Exception as e:
        print(f"[경고] 그림 실패: {e}")


# ───────────── 실행 ─────────────
def main():
    now = dt.datetime.now(K.NY)
    if now.weekday() >= 5 and not K.FORCE and not K.DIAGNOSE:
        print("주말. 종료.")
        return
    uni = K.load_all(ROOT, STATE)
    tickers = K.DIAGNOSE or list(uni)
    data = K.download(tickers, period="3y")
    if not data:
        K.post("⚠️ 깃발: 시세를 받지 못했습니다.")
        return
    found, why = [], {}
    for t in tickers:
        if t not in data:
            why[t] = {"일봉": "시세 없음", "주봉": "시세 없음"}
            continue
        df = data[t]
        name, kind = uni.get(t, ("", "stock"))
        bad = K.liquid(df, kind)
        if bad and not K.DIAGNOSE:
            continue
        why[t] = {}
        for P, d in ((DAILY, df), (WEEKLY, weekly(df))):
            try:
                r, w = find_flag(d, P)
            except Exception as e:
                r, w = None, f"계산 오류: {e}"
            if r:
                found.append({"t": t, "name": name, "kind": kind, **r})
            why[t][P["name"]] = w + (f" (참고: {bad})" if bad and w else "")

    if K.DIAGNOSE:
        out = []
        for t in K.DIAGNOSE:
            for tf in ("일봉", "주봉"):
                f = next((x for x in found if x["t"] == t and x["tf"] == tf), None)
                if f:
                    out.append(f"**{t} {tf}** ✅ 깃발 {'🚀 돌파' if f['stage'] == '돌파' else '🏁 형성 중'}"
                               + (" ⭐HTF" if f["htf"] else "") + (" (약돌파: 거래량 부족)" if f.get("weak") else "") + (" NR7" if f["nr7"] else "")
                               + f" · 깃대 +{f['gain']:.0f}% · 깃발 깊이 {f['depth']:.0f}% · 윗선 {K.px(f['ceil'])} ({f['pos']:+.1f}%)")
                else:
                    out.append(f"**{t} {tf}** ❌ {why.get(t, {}).get(tf, '알 수 없음')}")
        K.post("**깃발 진단**\n" + "\n".join(out))
        for f in found:
            safe_pic(f)
        return

    sent = K.Sent(STATE, 0)
    new = []
    for f in found:
        key = f"{f['tf']}|{f['stage']}|{f['t']}|{f['top']:.2f}"
        days = REALERT_BO if f["stage"] == "돌파" else REALERT_FORM
        d = sent.db.get(key)
        if K.FORCE or d is None or (sent.today - dt.date.fromisoformat(d)).days >= days:
            if f["stage"] == "형성" and not SHOW_FORMING:
                continue
            new.append(f)
            sent.mark(key)
    sent.save()

    session = max(d.index[-1] for d in data.values()).date()
    cnt = lambda tf, st: sum(1 for f in new if f["tf"] == tf and f["stage"] == st)
    K.post(f"**🏁 깃발 · 하이 타이트 플래그 | {session}**\n"
           f"일봉: 🚀 돌파 {cnt('일봉', '돌파')} · 🏁 형성 중 {cnt('일봉', '형성')}  |  "
           f"주봉: 🚀 돌파 {cnt('주봉', '돌파')} · 🏁 형성 중 {cnt('주봉', '형성')}  (새로 잡힌 것만, 확인 {len(data)}종목)")
    if not new:
        K.post("오늘 새로 잡힌 깃발 없음")
        return
    key = lambda r: (not r["htf"], not r["nr7"], r["tight"])
    for tf, unit in (("일봉", "봉"), ("주봉", "주")):
        for st, label in (("돌파", f"🚀 돌파 (최근 {BO_BARS}{unit}, 거래량 {BO_VOL_MIN:g}배↑)"),
                          ("형성", f"🏁 깃발 형성 중 (윗선 -{NEAR_PCT:g}% 안)")):
            rows = sorted([f for f in new if f["tf"] == tf and f["stage"] == st], key=key)
            if rows:
                table(f"{tf} · {label}", rows, unit)
    for tf in ("일봉", "주봉"):
        bo = sorted([f for f in new if f["tf"] == tf and f["stage"] == "돌파"], key=key)[:IMG_BO]
        fm = sorted([f for f in new if f["tf"] == tf and f["stage"] == "형성"], key=key)[:IMG_FORM]
        for f in bo + fm:
            safe_pic(f)
    K.post("표시: ⭐ = 하이 타이트 플래그(깃대 +90%↑ 8주 안, 깃발 깊이 20%↓) · NR7 = 마지막 봉 폭이 7봉 중 최소 · "
           "약돌파 = 윗선은 넘었지만 거래량이 기준 미만이라 형성 중으로 분류 · "
           "윗선 = 깃발 최근 고점(돌파 기준) · 거리% = 종가가 윗선보다 몇 % 위/아래 · 깃대% = 깃대 상승률 · "
           "깃대봉/깃발봉 = 길이 · 깊이 = 꼭대기 대비 깃발 최저 종가 하락 % · 폭% = 최근 깃발 폭 ÷ 깃대 높이 · "
           "깃발량 = 깃발 평균 거래량 ÷ 깃대 평균 (작을수록 조용히 쉬는 중) · 거래량 = 돌파 봉(형성 중은 마지막 봉) ÷ 평균")


if __name__ == "__main__":
    sys.exit(main())

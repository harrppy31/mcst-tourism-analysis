# -*- coding: utf-8 -*-
"""3.1.2~3 장소 추천가능성 Q(j), 지역 활동구성 w_jv, 거리 D(i,j)의 재료 만들기
   Q(j) = 0.7·R(j) + 0.3·B(j)
     R(j) 2025년 전통·역사 관광지 입장객 규모(내·외국인 합계, 제곱근 후 0~1 정규화) — 관광자원이 실제로 이용되는가
     B(j) = 1 − F(j)  불균형 보정. F는 2025년 외국인 카드소비 규모(제곱근 후 0~1).
            외국인 소비가 이미 큰 지역은 낮추고, 자원은 있으나 외국인 유입이 적은 지역을 끌어올린다.
            (근거: 2.7의 B유형 = 관광지 이용은 많으나 외국인 소비가 낮은 지역 / 문체부 업무계획 '수도권 집중 → 다극 체계')
     ※ 외국인 소비가 하위 5%인 지역은 접근 기반 자체가 미비하므로 후보에서 제외
   w_jv 지역의 활동유형 구성비: 기본은 지점 수 비중, 민감도용으로 입장객 비중도 함께 산출
   거리는 점수항이 아니라 후보 필터로 쓴다(3_3): 체류 5일 이하 50km, 6~7일 150km, 8일 이상 전국.
     "현재 일정에서 현실적으로 방문 가능한 지역을 먼저 제한한 뒤, 그 안에서 A×Q로 순위를 매긴다"
   ※ 좌표는 통계청 2018년 시군구 경계. 카드 자료가 군위군을 경북으로 분류해 이에 맞춤(인천 남구→미추홀구).
   입력: tab2_7_3_sgg_types.csv, tab2_7_5b_sites_by_sgg.csv, tab2_7_5c_visitors_by_sgg.csv
   산출: tab3_2_1 장소 점수표(Q·R·B·F·w_jv 두 버전·좌표) / tab3_2_2 중심좌표 / tab3_2_3 제외 지역 / fig3_2_1 Q 상위·유형별"""
from common import *
import json, urllib.request, re

GEO_URL = ("https://raw.githubusercontent.com/southkorea/southkorea-maps/master/"
           "kostat/2018/json/skorea-municipalities-2018-geo.json")
CENTROID = ROOT / "data" / "sgg_centroid.csv"
SIDO_CD = {"11":"서울","21":"부산","22":"대구","23":"인천","24":"광주","25":"대전","26":"울산","29":"세종",
           "31":"경기","32":"강원","33":"충북","34":"충남","35":"전북","36":"전남","37":"경북","38":"경남","39":"제주"}
ACTS = ["고궁·역사유적", "전통문화체험", "박물관·전시관"]
W_R, W_B = 0.7, 0.3          # Q = W_R·자원 규모 + W_B·불균형 보정 (설계값, 민감도 3_3에서 확인)
F_CUT = 0.05                 # 외국인 소비 하위 5% 제외

def build_centroid():
    from shapely.geometry import shape
    from shapely.ops import unary_union
    print("시군구 경계(geojson) 내려받는 중...")
    gj = json.loads(urllib.request.urlopen(GEO_URL, timeout=180).read().decode("utf-8"))
    rows = []
    for ft in gj["features"]:
        p = ft["properties"]; nm = p["name"]; m = re.match(r"^(.+?시)[가-힣]+구$", nm)   # 수원시장안구 → 수원시
        rows.append({"시도": SIDO_CD.get(str(p["code"])[:2]), "군구": m.group(1) if m else ("세종" if nm == "세종시" else nm), "geom": shape(ft["geometry"])})
    out = [{"SGG": f"{s} {g}", "시도": s, "군구": g, "lon": round(u.x, 5), "lat": round(u.y, 5)}
           for (s, g), grp in pd.DataFrame(rows).groupby(["시도", "군구"])
           for u in [unary_union(list(grp.geom)).representative_point()]]
    cen = pd.DataFrame(out)
    cen.loc[cen.SGG == "인천 남구", ["군구", "SGG"]] = ["미추홀구", "인천 미추홀구"]
    cen.loc[cen.SGG == "대구 군위군", ["시도", "SGG"]] = ["경북", "경북 군위군"]
    cen = cen.sort_values("SGG").reset_index(drop=True)
    CENTROID.parent.mkdir(parents=True, exist_ok=True); cen.to_csv(CENTROID, index=False, encoding="utf-8-sig")
    return cen

cen = pd.read_csv(CENTROID, encoding="utf-8-sig") if CENTROID.exists() else build_centroid()
cen.to_csv(TAB/"tab3_2_2_sgg_centroid.csv", index=False, encoding="utf-8-sig")
print(f"[중심좌표] {len(cen)}개 시군구 (2018년 경계)")

# ---- Q(j) = 0.5·R + 0.5·F ----
def norm01(s):
    """제곱근 변환 후 0~1 정규화. 로그는 큰 지역과 중간 지역의 격차를 지나치게 압축한다
       (종로 1,146만 vs 구리 25만 = 46배가 로그에서는 거의 사라짐)."""
    x = np.sqrt(s.clip(lower=0)); return (x - x.min()) / (x.max() - x.min())
ty = pd.read_csv(TAB/"tab2_7_3_sgg_types.csv", encoding="utf-8-sig")
q = ty[["SGG", "시도", "유형", "입장객_만", "소비액_억", "지점수"]].copy()
cut = q.소비액_억.quantile(F_CUT)
drop = q[q.소비액_억 < cut][["SGG", "시도", "유형", "입장객_만", "소비액_억"]].sort_values("소비액_억")
drop.round(2).to_csv(TAB/"tab3_2_3_excluded.csv", index=False, encoding="utf-8-sig")
print(f"[제외] 외국인 소비 하위 {F_CUT:.0%}({cut:.2f}억 미만) {len(drop)}곳 — 외국인 접근 기반 미비\n", drop.round(2).to_string(index=False))
q = q[q.소비액_억 >= cut].reset_index(drop=True)
q["R"] = norm01(q.입장객_만); q["F"] = norm01(q.소비액_억); q["B"] = 1 - q.F
q["Q"] = (W_R*q.R + W_B*q.B).clip(0, 1)

# ---- w_jv: 활동유형 구성비 (지점 수 / 입장객) ----
def mix(path, tag):
    m = pd.read_csv(TAB/path, encoding="utf-8-sig")
    m = m.rename(columns={m.columns[0]: "SGG"}).set_index("SGG")
    cols = [c for c in ACTS if c in m.columns]
    m = m[cols].div(m[cols].sum(axis=1).replace(0, np.nan), axis=0)
    return m.rename(columns={c: f"w_{tag}_{c}" for c in cols})
q = q.merge(mix("tab2_7_5b_sites_by_sgg.csv", "지점").reset_index(), on="SGG", how="left") \
     .merge(mix("tab2_7_5c_visitors_by_sgg.csv", "입장객").reset_index(), on="SGG", how="left") \
     .merge(cen[["SGG", "lon", "lat"]], on="SGG", how="left")
for c in [c for c in q.columns if c.startswith("w_")]: q[c] = q[c].fillna(0)
miss = q[q.lat.isna()].SGG.tolist()
if miss: print("좌표 없는 시군구:", miss)
q = q.dropna(subset=["lat"]).reset_index(drop=True).round(4)
q.to_csv(TAB/"tab3_2_1_place_score.csv", index=False, encoding="utf-8-sig")
print(f"\n[장소 점수] {len(q)}개 시군구 · Q = {W_R}·자원 규모 R + {W_B}·불균형 보정 B (B = 1 − 외국인 소비 F)")
print("\n[Q 상위 15]\n", q.nlargest(15, "Q")[["SGG","유형","입장객_만","소비액_억","R","F","B","Q"]].round(2).to_string(index=False))
print("\n[유형별 Q 평균]\n", q.groupby("유형").Q.agg(["size","mean","min","max"]).round(3).to_string())
print("\n[활동구성비: 지점 수 vs 입장객 기준 차이 상위 8]")
d_ = q.assign(diff=(q[[f"w_지점_{a}" for a in ACTS if f'w_지점_{a}' in q]].values - q[[f"w_입장객_{a}" for a in ACTS if f'w_입장객_{a}' in q]].values).__abs__().max(axis=1))
print(d_.nlargest(8, "diff")[["SGG"] + [f"w_지점_{a}" for a in ACTS] + [f"w_입장객_{a}" for a in ACTS]].round(2).to_string(index=False))

# ---- 거리 계산 (점수가 아니라 후보 필터용) ----
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0; p1, p2 = np.radians(lat1), np.radians(lat2); dp, dl = p2-p1, np.radians(lon2-lon1)
    return 2*R*np.arcsin(np.sqrt(np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2))
def distance_from(origin_sgg, places=None):
    p = q if places is None else places
    o = cen[cen.SGG == origin_sgg]
    if not len(o): raise ValueError(f"좌표 없음: {origin_sgg}")
    return pd.DataFrame({"SGG": p.SGG.values, "거리km": haversine(o.lat.iloc[0], o.lon.iloc[0], p.lat.values, p.lon.values)})
rows = []
for org in ["서울 중구", "부산 해운대구", "경북 경주시", "전북 전주시"]:
    try: d_ = distance_from(org)
    except ValueError: continue
    rows.append({"출발지": org, "50km 이내": int((d_.거리km <= 50).sum()), "150km 이내": int((d_.거리km <= 150).sum()), "전국": len(d_)})
reach = pd.DataFrame(rows); reach.to_csv(TAB/"tab3_2_4_reachable.csv", index=False, encoding="utf-8-sig")
print("\n[체류일수별 후보 지역 수] 5일 이하 50km / 6~7일 150km / 8일 이상 전국\n", reach.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 6)); CT = {"A":"#2E7D5B","B":"#C0392B","C":"#E0A030","D":"#5B7A8C"}
top = q.nlargest(25, "Q").sort_values("Q")
ax.barh(top.SGG, top.Q, color=[CT[t[0]] for t in top.유형])
for i, v in enumerate(top.Q): ax.text(v+.005, i, f"{v:.2f}", va="center", fontsize=8)
ax.set_xlabel(f"장소 추천가능성 Q = {W_R} × 자원 규모(입장객) + {W_B} × 불균형 보정(1 − 외국인 소비)")
ax.set_title("장소 추천가능성 상위 25개 시군구 — B유형(자원↑·외국인 소비↓)이 상위에 오른다")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=v, label=k) for k, v in CT.items()], fontsize=8, frameon=False, loc="lower right")
ax.spines[["top","right"]].set_visible(False); savefig("fig3_2_1_place_score")
print("\n3.2 완료: tab3_2_1~2, fig3_2_1")
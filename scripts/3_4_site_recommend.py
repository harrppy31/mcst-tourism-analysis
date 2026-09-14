# -*- coding: utf-8 -*-
"""3.1.5 지점 추천: 추천된 시군구 안에서 어느 관광지를 갈 것인가
   T(i,k) = P_유형(k)(i) × 규모(k)
     P_유형(k)(i) 3_1의 활동별 참여 예측확률 중 지점 k의 분류에 해당하는 값
     규모(k)      그 지점의 2025년 입장객(내·외국인 합계)을 해당 시군구 안에서 제곱근 정규화
   시군구 추천(3_3)과 같은 구조다. 사람의 활동 성향과 지점의 유형·규모를 곱해 순위를 매긴다.
   ※ 입장객은 내·외국인 합계이므로 '얼마나 크고 실제로 이용되는 지점인가'까지만 말한다.
      다국어 안내·예약 가능 여부 등 외국인 친화도는 자료에 없어 반영하지 못했다(TourAPI 확장 과제).
   입력: data/주요관광지점입장객/{주요관광지점_입장객.xlsx, 관광지_분류_최종.csv}, outputs/tables/3_1_model.pkl
   산출: tab3_4_1 지점 목록(시군구×지점×분류×입장객×시군구 내 규모) / tab3_4_2 대표 사례별 지점 추천"""
from common import *
import pickle, patsy

SITE_DIR = ROOT / "data" / "주요관광지점입장객"
ACTS = ["고궁·역사유적", "전통문화체험", "박물관·전시관"]
P_KEY = {"고궁·역사유적": "고궁·역사유적지", "전통문화체험": "전통문화체험", "박물관·전시관": "박물관·전시관"}
SIDO = {"강원특별자치도":"강원","경기도":"경기","경상남도":"경남","경상북도":"경북","대구광역시":"대구","대전광역시":"대전","부산광역시":"부산",
        "서울특별시":"서울","세종특별자치시":"세종","울산광역시":"울산","인천광역시":"인천","전북특별자치도":"전북","제주특별자치도":"제주","충청남도":"충남","충청북도":"충북"}
GJ = {"동구","서구","남구","북구","광산구"}

# ---- 지점 목록 만들기 (2.7과 같은 규칙) ----
raw = pd.read_excel(SITE_DIR/"주요관광지점_입장객.xlsx", dtype=str).rename(columns={"내/외국인":"구분"})
raw["n"] = pd.to_numeric(raw["인원"].astype(str).str.replace(",", "", regex=False), errors="coerce")
raw["시도n"] = [("광주" if g in GJ else "전남") if s == "전남광주통합특별시" else SIDO.get(s, s) for s, g in zip(raw.시도, raw.군구)]
raw["군구n"] = raw.군구.replace({"세종특별자치시":"세종", "통합창원시":"창원시"})
raw["SGG"] = raw.시도n + " " + raw.군구n
raw.loc[raw.SGG == "대구 군위군", "SGG"] = "경북 군위군"
cls = pd.read_csv(SITE_DIR/"관광지_분류_최종.csv", encoding="utf-8-sig")[["시도","군구","관광지","분류","전통역사"]]
cls["전통역사"] = cls.전통역사.astype(str).str.lower().eq("true")
raw = raw.merge(cls, on=["시도","군구","관광지"], how="left")
site = raw[(raw.구분 == "합계") & (raw.연도.astype(str) == "2025") & (raw.전통역사 == True)] \
         .groupby(["SGG","관광지","분류"], as_index=False).n.sum().rename(columns={"n":"입장객"})
site = site[site.입장객 > 0].copy()
# 시군구 안에서 규모 정규화 (제곱근). 지점이 하나면 1.0
g = site.groupby("SGG").입장객
site["규모"] = np.sqrt(site.입장객)
lo, hi = g.transform("min").pipe(np.sqrt), g.transform("max").pipe(np.sqrt)
site["규모"] = np.where(hi > lo, (site.규모 - lo) / (hi - lo), 1.0)
site["규모"] = 0.3 + 0.7*site.규모          # 최하위 지점도 완전히 0이 되지 않도록 하한
site.round(3).to_csv(TAB/"tab3_4_1_sites.csv", index=False, encoding="utf-8-sig")
print(f"[지점 목록] {len(site):,}곳 · {site.SGG.nunique()}개 시군구")
print(site.분류.value_counts().to_string())
print("\n[지점이 가장 많은 시군구]\n", site.groupby("SGG").agg(지점수=("관광지","size"), 입장객만=("입장객", lambda x: x.sum()/1e4)).nlargest(8, "지점수").round(1).to_string())

# ---- 사람 점수 불러오기 ----
with open(TAB/"3_1_model.pkl", "rb") as f: M = pickle.load(f)
DI = patsy.dmatrix(M["formula"], M["ref_frame"], return_type="dataframe").design_info
def person_scores(u):
    row = pd.DataFrame([{"nat_grp": u["국적"], "first_visit": int(u["첫방문"]), "TYPl": u["여행형태"],
                         "D_SEX": u["성별"], "D_AGE": u["연령대"], "log_stay_c": np.log(u["체류일"]) - M["log_stay_mean"]}])
    X = np.asarray(patsy.build_design_matrices([DI], row)[0])
    return {k: float(1/(1+np.exp(-(X @ m["params"].values)))[0]) for k, m in M["models"].items()}

def recommend_sites(u, sgg, topn=3):
    """추천된 시군구 sgg 안에서 이용자 u에게 맞는 지점 상위 topn"""
    p = person_scores(u); s = site[site.SGG == sgg].copy()
    if not len(s): return pd.DataFrame(), p
    s["P"] = s.분류.map(lambda c: p[P_KEY[c]]); s["T"] = s.P * s.규모
    return s.nlargest(topn, "T")[["관광지","분류","입장객","규모","P","T"]], p

# ---- 대표 사례 ----
CASES = [
    {"이름":"일본·3일·개별·첫방문",    "국적":"일본", "체류일":3,  "여행형태":"개별", "첫방문":1, "성별":1, "연령대":2},
    {"이름":"미주·10일·개별·첫방문",  "국적":"미주", "체류일":10, "여행형태":"개별", "첫방문":1, "성별":1, "연령대":4},
    {"이름":"동남아·7일·개별·첫방문", "국적":"동남아","체류일":7, "여행형태":"개별", "첫방문":1, "성별":2, "연령대":2},
    {"이름":"중국·5일·단체·첫방문",   "국적":"중국", "체류일":5,  "여행형태":"단체", "첫방문":1, "성별":2, "연령대":3}]
TARGETS = ["서울 종로구", "경북 경주시", "충남 부여군"]
rows = []
for c in CASES:
    for sgg in TARGETS:
        rec, p = recommend_sites(c, sgg)
        for rk, (_, r) in enumerate(rec.iterrows(), 1):
            rows.append({"사례": c["이름"], "시군구": sgg, "순위": rk, "관광지": r.관광지, "분류": r.분류,
                         "입장객(만)": round(float(r["입장객"])/1e4, 1), "규모": round(float(r["규모"]), 2), "P": round(float(r["P"]), 3), "T": round(float(r["T"]), 3),
                         "P 고궁/체험/박물관": f"{p['고궁·역사유적지']:.2f}/{p['전통문화체험']:.2f}/{p['박물관·전시관']:.2f}"})
t2 = pd.DataFrame(rows); t2.to_csv(TAB/"tab3_4_2_site_cases.csv", index=False, encoding="utf-8-sig")
print("\n[대표 사례별 지점 추천]")
for sgg in TARGETS:
    print(f"\n── {sgg}")
    print(t2[t2.시군구 == sgg].pivot_table(index="순위", columns="사례", values="관광지", aggfunc="first").to_string())
print("\n[표 3-4-2 전체]\n", t2.to_string(index=False))
print("\n3.4 완료: tab3_4_1~2")
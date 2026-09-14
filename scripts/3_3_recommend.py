# -*- coding: utf-8 -*-
"""3.1.4~5 추천: 이동 가능 지역을 먼저 거른 뒤 S(i,j) = A(i,j) × Q(j) 로 순위. 그리고 내부 점검
   ① 거리 필터: 체류 5일 이하 50km / 6~7일 150km / 8일 이상 전국 — "일정상 갈 수 없는 곳을 먼저 제외"
   ② 후보 안에서 S = A(i,j) × Q(j) 로 순위. 점수가 비슷하면 가까운 지역 우선(동점 처리).
      A = Σ_v w_jv·P_v(i) 활동 적합도 / Q = 0.7·자원 규모 R + 0.3·불균형 보정 B(=1−외국인 소비 F)
   거리를 점수로 곱하지 않는 이유: 45km의 좋은 자원이 5km의 약한 자원에 지는 것을 막기 위함.
   거리의 역할은 "갈 수 있는가"이지 "가까울수록 좋다"가 아니다.
   점검 ① 대표 사례 10명 ② Q 가중치 ③ 활동구성비 기준 ④ 반경 기준(40/60km, 120/180km) ⑤ B유형 노출률
   산출: tab3_3_1 사례별 Top 3 / tab3_3_2 설정 변경 시 Top 3 유지율 / tab3_3_3 사례×설정 Top 3 / tab3_3_4 B유형 노출률 / fig3_3_1 점검 요약"""
from common import *
import pickle, patsy
from scipy.stats import kendalltau

Q0 = pd.read_csv(TAB/"tab3_2_1_place_score.csv", encoding="utf-8-sig")
cen = pd.read_csv(TAB/"tab3_2_2_sgg_centroid.csv", encoding="utf-8-sig")
with open(TAB/"3_1_model.pkl", "rb") as f: M = pickle.load(f)
DI = patsy.dmatrix(M["formula"], M["ref_frame"], return_type="dataframe").design_info
ACTS = ["고궁·역사유적", "전통문화체험", "박물관·전시관"]
MAXKM = {5: 50, 7: 150, 99: None}       # 체류일수별 이동 가능 반경(km). 운영 규칙이며 ④에서 민감도 확인
P_KEY = {"고궁·역사유적": "고궁·역사유적지", "전통문화체험": "전통문화체험", "박물관·전시관": "박물관·전시관"}

def person_scores(u):
    """이용자 입력 → 활동별 참여 예측확률 P_v(i)"""
    row = pd.DataFrame([{"nat_grp": u["국적"], "first_visit": int(u["첫방문"]), "TYPl": u["여행형태"],
                         "D_SEX": u["성별"], "D_AGE": u["연령대"], "log_stay_c": np.log(u["체류일"]) - M["log_stay_mean"]}])
    X = np.asarray(patsy.build_design_matrices([DI], row)[0])
    return {k: float(1/(1+np.exp(-(X @ m["params"].values)))[0]) for k, m in M["models"].items()}

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0; p1, p2 = np.radians(lat1), np.radians(lat2); dp, dl = p2-p1, np.radians(lon2-lon1)
    return 2*R*np.arcsin(np.sqrt(np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2))

def max_km(stay, mx=None):
    """체류일수 → 이동 가능 반경. 체류가 짧으면 먼 후보를 애초에 제외한다."""
    mx = mx or MAXKM
    return mx[5] if stay <= 5 else (mx[7] if stay <= 7 else mx[99])

def score(u, w_R=.7, w_B=.3, mix="지점", topn=None, mx=None):
    q = Q0.copy()
    q["Q"] = (w_R*q.R + w_B*q.B).clip(0, 1)
    p = person_scores(u)
    wcols = [f"w_{mix}_{a}" for a in ACTS if f"w_{mix}_{a}" in q.columns]
    q["A"] = sum(q[f"w_{mix}_{a}"] * p[P_KEY[a]] for a in ACTS if f"w_{mix}_{a}" in q.columns)
    q.loc[q[wcols].sum(axis=1) == 0, "A"] = p["전통 활동 전체"]        # 유형 정보 없는 지역
    o = cen[cen.SGG == u["체류지역"]].iloc[0]
    q["거리km"] = haversine(o.lat, o.lon, q.lat.values, q.lon.values)
    lim = max_km(u["체류일"], mx)                 # ① 거리 필터
    if lim is not None:
        within = q[q.거리km <= lim]
        q = within if len(within) >= 3 else q.nsmallest(3, "거리km")   # 후보가 3곳 미만이면 가까운 3곳
    q["S"] = q.A * q.Q                            # ② 후보 안에서 순위 (거리는 점수에 곱하지 않음)
    q = q.sort_values(["S", "거리km"], ascending=[False, True])        # 동점이면 가까운 곳 우선
    return (q if topn is None else q.head(topn)), p

CASES = [
    {"이름":"일본·3일·서울 중구·개별·첫방문",      "국적":"일본",     "체류일":3,  "여행형태":"개별", "첫방문":1, "성별":1, "연령대":2, "체류지역":"서울 중구"},
    {"이름":"일본·10일·서울 중구·개별·첫방문",     "국적":"일본",     "체류일":10, "여행형태":"개별", "첫방문":1, "성별":1, "연령대":2, "체류지역":"서울 중구"},
    {"이름":"중국·5일·서울 강남구·단체·첫방문",    "국적":"중국",     "체류일":5,  "여행형태":"단체", "첫방문":1, "성별":2, "연령대":3, "체류지역":"서울 강남구"},
    {"이름":"유럽·10일·서울 종로구·개별·첫방문",   "국적":"유럽",     "체류일":10, "여행형태":"개별", "첫방문":1, "성별":2, "연령대":3, "체류지역":"서울 종로구"},
    {"이름":"대만·홍콩·4일·부산 해운대구·개별·재방문","국적":"대만·홍콩","체류일":4,  "여행형태":"개별", "첫방문":0, "성별":2, "연령대":2, "체류지역":"부산 해운대구"},
    {"이름":"미주·7일·경북 경주시·개별·첫방문",    "국적":"미주",     "체류일":7,  "여행형태":"개별", "첫방문":1, "성별":1, "연령대":4, "체류지역":"경북 경주시"},
    {"이름":"중국·3일·서울 중구·개별·재방문",      "국적":"중국",     "체류일":3,  "여행형태":"개별", "첫방문":0, "성별":2, "연령대":3, "체류지역":"서울 중구"},
    {"이름":"동남아·7일·서울 마포구·개별·첫방문",  "국적":"동남아",   "체류일":7,  "여행형태":"개별", "첫방문":1, "성별":2, "연령대":2, "체류지역":"서울 마포구"},
    {"이름":"미주·10일·서울 중구·개별·첫방문",    "국적":"미주",     "체류일":10, "여행형태":"개별", "첫방문":1, "성별":1, "연령대":4, "체류지역":"서울 중구"},
    {"이름":"유럽·3일·서울 종로구·개별·첫방문",    "국적":"유럽",     "체류일":3,  "여행형태":"개별", "첫방문":1, "성별":2, "연령대":3, "체류지역":"서울 종로구"}]

# ---- ① 대표 사례 Top 3 ----
rows = []
for c in CASES:
    try: rec_all, p = score(c)
    except (ValueError, IndexError): print("건너뜀(좌표 없음):", c["이름"]); continue
    rec = rec_all.head(3)
    for rk, (_, r) in enumerate(rec.iterrows(), 1):
        rows.append({"사례": c["이름"], "순위": rk, "추천 지역": r.SGG, "유형": r.유형[0], "거리km": round(r.거리km),
                     "A": round(r.A, 3), "Q": round(r.Q, 3), "S": round(r.S, 4), "후보수": len(rec_all),
                     "P 고궁/체험/박물관": f"{p['고궁·역사유적지']:.2f}/{p['전통문화체험']:.2f}/{p['박물관·전시관']:.2f}"})
t1 = pd.DataFrame(rows); t1.to_csv(TAB/"tab3_3_1_cases.csv", index=False, encoding="utf-8-sig")
print("[표 3-3-1] 대표 사례별 추천 Top 3\n", t1.to_string(index=False))

# ---- ②③ 설정 변경 시 Top 3가 유지되는가 ----
VAR = {"기본 (Q 0.7R+0.3B · 지점 수 비중)": {},
       "Q 0.6R+0.4B (불균형 보정 ↑)":      {"w_R": .6, "w_B": .4},
       "Q 0.8R+0.2B (자원 규모 ↑)":        {"w_R": .8, "w_B": .2},
       "활동구성비를 입장객 기준으로":      {"mix": "입장객"},
       "반경 축소 (40 / 120km)":             {"mx": {5: 40,  7: 120, 99: None}},
       "반경 확대 (60 / 180km)":             {"mx": {5: 60,  7: 180, 99: None}}}
rows, cmp_rows = [], []
for c in CASES:
    try: base, _ = score(c)
    except (ValueError, IndexError): continue
    b3 = list(base.head(3).SGG); bs = base.set_index("SGG").S
    for lab, kw in VAR.items():
        v, _ = score(c, **kw); v3 = list(v.head(3).SGG); vs = v.set_index("SGG").S
        common = bs.index.intersection(vs.index)
        rows.append({"설정": lab, "사례": c["이름"], "Top3 일치": len(set(b3) & set(v3))/3,
                     "1순위 동일": int(b3[0] == v3[0]), "순위상관τ": kendalltau(bs[common].rank(), vs[common].rank()).statistic})
        cmp_rows.append({"사례": c["이름"], "설정": lab, "Top 3": " · ".join(v3)})
t2 = pd.DataFrame(rows).groupby("설정").agg(Top3_일치율=("Top3 일치","mean"), _1순위_동일=("1순위 동일","mean"), 순위상관τ=("순위상관τ","mean"), 사례수=("사례","size")).round(3).reindex(VAR)
t2.to_csv(TAB/"tab3_3_2_robustness.csv", encoding="utf-8-sig"); print("\n[표 3-3-2] 설정을 바꿨을 때 Top 3가 유지되는가\n", t2.to_string())
t3 = pd.DataFrame(cmp_rows).pivot(index="사례", columns="설정", values="Top 3")[list(VAR)]
t3.to_csv(TAB/"tab3_3_3_top3_compare.csv", encoding="utf-8-sig"); print("\n[표 3-3-3] 사례 × 설정별 Top 3\n", t3.to_string())

# ---- ④ B유형 노출률: 가상 이용자 격자 ----
import itertools
GRID = [{"국적":n, "체류일":s_, "여행형태":t, "첫방문":f, "성별":1, "연령대":3, "체류지역":o}
        for n, s_, t, f, o in itertools.product(NATS, [3,5,7,10], ["개별","단체"], [1,0],
                                                ["서울 중구","서울 강남구","부산 해운대구","경북 경주시","전북 전주시","광주 동구"])
        if o in set(cen.SGG) and o in set(Q0.SGG)]
rows = []
for u in GRID:
    for lab, kw in VAR.items():
        v, _ = score(u, **kw); t3_ = v.head(3)
        rows.append({"설정": lab, "국적": u["국적"], "체류일": u["체류일"], "출발지": u["체류지역"],
                     "B 포함": int(t3_.유형.str.startswith("B").any()), "A 포함": int(t3_.유형.str.startswith("A").any()),
                     "비수도권 포함": int((~t3_.SGG.str.split(" ").str[0].isin(["서울","경기","인천"])).any())})
E = pd.DataFrame(rows)
t4 = pd.concat([E.groupby("설정")[["B 포함","비수도권 포함"]].mean().assign(구분="설정별").reset_index().rename(columns={"설정":"범주"}),
                E[E.설정.str.startswith("기본")].groupby("출발지")[["B 포함","비수도권 포함"]].mean().assign(구분="출발지별(기본)").reset_index().rename(columns={"출발지":"범주"}),
                E[E.설정.str.startswith("기본")].groupby("체류일")[["B 포함","비수도권 포함"]].mean().assign(구분="체류일별(기본)").reset_index().rename(columns={"체류일":"범주"})])
t4 = t4[["구분","범주","B 포함","비수도권 포함"]].round(3); t4.to_csv(TAB/"tab3_3_4_typeB_exposure.csv", index=False, encoding="utf-8-sig")
print(f"\n[표 3-3-4] 가상 이용자 {len(GRID)}명 · 상위 3에 B유형이 포함된 비율 (기본 설정 {E[E.설정.str.startswith('기본')]['B 포함'].mean():.1%})\n", t4.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
t2.dropna().plot(kind="barh", y=["Top3_일치율","_1순위_동일","순위상관τ"], ax=axes[0], color=["#8e44ad","#27ae60","#95a5a6"], width=.72)
axes[0].set_xlim(0, 1.05); axes[0].set_xlabel("기본 설정과의 일치도"); axes[0].set_ylabel("")
axes[0].set_title("설정 변경에 따른 추천 안정성"); axes[0].legend(["Top 3 일치율","1순위 동일","순위상관 τ"], fontsize=8, frameon=False)
sub = t1[t1.순위 == 1]
axes[1].barh(sub.사례, sub.A, color="#c0392b", label="A 활동 적합도")
axes[1].barh(sub.사례, sub.Q, left=sub.A, color="#2980b9", label="Q 장소 추천가능성")
for i, (_, r) in enumerate(sub.iterrows()): axes[1].text(r.A+r.Q+.03, i, f"{r['추천 지역']} (S={r.S:.3f})", va="center", fontsize=8)
axes[1].set_xlim(0, 2.6); axes[1].set_xlabel("두 항의 값 (누적 표시, 각 0~1)"); axes[1].set_title("1순위 추천이 어떤 항에서 나왔는가"); axes[1].legend(fontsize=8, frameon=False)
axes[1].tick_params(axis="y", labelsize=8)
e = E[E.설정.str.startswith("기본")].groupby("출발지")["B 포함"].mean()*100
axes[2].bar(range(len(e)), e.values, color="#C0392B", width=.6)
axes[2].set_xticks(range(len(e))); axes[2].set_xticklabels(e.index, fontsize=8, rotation=20, ha="right")
for i, v in enumerate(e.values): axes[2].text(i, v+1, f"{v:.0f}%", ha="center", fontsize=8.5)
axes[2].set_ylabel("%"); axes[2].set_title("출발지별 상위 3에 B유형이 포함된 비율")
for ax in axes: ax.spines[["top","right"]].set_visible(False)
savefig("fig3_3_1_validation", rect=(0,.05,1,1)); print("\n3.3 완료: tab3_3_1~4, fig3_3_1")
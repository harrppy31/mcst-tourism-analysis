# -*- coding: utf-8 -*-
"""2.7 어디서 받아낼 수 있는가 — 신한카드 × 주요관광지점 입장객
   ① 설문–카드 국적권 교차검증 (지방 방문율 vs 지방 소비 비중), 국적권별 상위 시군구
   ② 시군구 4유형: X=전통·역사 관광지 입장객(2025, 내·외국인 합) / Y=외국인 카드소비(2025), 각 축 중앙값 기준 (팀원 설계)
   ③ B유형 상세, 시도×유형, 전통·역사 관광지 유형별 지점 수(체험형 부족)
   입력(원자료): data/신한카드데이터/신한카드_2개년.csv · data/주요관광지점입장객/주요관광지점_입장객.xlsx(시도·군구·관광지·연도·내/외국인·인원)
        data/주요관광지점입장객/관광지_분류_최종.csv (지점명 정규식+수동 검수로 만든 전통·역사 분류표 — 재계산 불가한 입력 자료)
   4유형 계산은 팀원 신카최종.py의 절차를 그대로 따르되 여기서 다시 계산한다. 팀원 결과표(유형별_최종.csv)는 읽지 않는다.
   산출: tab2_7_0 시군구별 카드 지표(2024·2025) / tab2_7_1 교차검증 / tab2_7_2 국적권 상위 시군구 / tab2_7_3 4유형 목록(+3b 유형별 요약, 3c 경계 지역)
        tab2_7_4 시도×유형 / tab2_7_5 관광지 유형별 지점 수 / tab2_7_5b 시군구×유형 지점 수 / tab2_7_5c 시군구×유형 입장객
        fig2_7_1 교차검증 덤벨 / fig2_7_2 4유형 산점 / fig2_7_3 B유형 막대 / fig2_7_4 시도별 B·C / fig2_7_5 지도(geopandas 있을 때)"""
from card_common import *
from scipy.stats import spearmanr, pearsonr

SITE_DIR = ROOT / "data" / "주요관광지점입장객"
SITE_XLSX, CLS_CSV = SITE_DIR / "주요관광지점_입장객.xlsx", SITE_DIR / "관광지_분류_최종.csv"
LAB = {(1,1):"A 실적↑ 소비↑", (1,0):"B 실적↑ 소비↓", (0,1):"C 실적↓ 소비↑", (0,0):"D 실적↓ 소비↓"}; ORD = list(LAB.values())
CT = {"A 실적↑ 소비↑":"#2E7D5B", "B 실적↑ 소비↓":"#C0392B", "C 실적↓ 소비↑":"#E0A030", "D 실적↓ 소비↓":"#5B7A8C"}

d = read_card(usecols=["nat7", "가맹시", "SGG", "year", "VLM", "USEC"])
d["metro"] = d.가맹시.isin(METRO)

# ============ ① 국적권 교차검증 ============
c = d.groupby("nat7").apply(lambda g: pd.Series({"카드 총액(억)": g.VLM.sum()/1e8, "카드 지방 소비 비중%": g.loc[~g.metro,"VLM"].sum()/g.VLM.sum()*100,
                                                 "카드 서울 소비 비중%": g.loc[g.가맹시=="서울","VLM"].sum()/g.VLM.sum()*100, "건당 금액(만원)": g.VLM.sum()/g.USEC.sum()/1e4})).round(1)
sv = load_all(); g25 = sv[sv.year==2025]
s = g25.groupby("nat_grp").apply(lambda x: pd.Series({"설문 지방 방문율%": wm(x.KWONB2.fillna(0).astype(float)>0, x[W])*100,
                                                       "설문 전통 참여율%": wm(x.part_trad_any, x[W])*100, "설문 평균 체류(일)": wm(x.stay.dropna(), x.loc[x.stay.notna(), W])})).round(1)
t1 = pd.concat([c, s], axis=1).loc[NATS]; t1.to_csv(TAB/"tab2_7_1_nat_crosscheck.csv", encoding="utf-8-sig")
rho, p = spearmanr(t1.drop("기타")["카드 지방 소비 비중%"], t1.drop("기타")["설문 지방 방문율%"])
print("[국적권 교차표]\n", t1.to_string(), f"\n순위상관(기타 제외) rho={rho:.2f}, p={p:.3f}")
o = t1.sort_values("설문 지방 방문율%"); fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, col_, ttl, colr in zip(axes, ["설문 지방 방문율%","카드 지방 소비 비중%"], ["설문: 지방(비수도권) 방문 관광객 비율 (2025)","카드: 비수도권 가맹점 소비 비중 (2024–25)"], ["#8e44ad","#c0392b"]):
    ax.hlines(range(len(o)), 0, o[col_], color="#bdc3c7", lw=2); ax.plot(o[col_], range(len(o)), "o", color=colr, ms=9)
    for i, v in enumerate(o[col_]): ax.text(v+o[col_].max()*.02, i, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(range(len(o))); ax.set_yticklabels(o.index); ax.set_title(ttl, fontsize=10.5); ax.set_xlim(0, o[col_].max()*1.25); ax.spines[["top","right"]].set_visible(False)
plt.suptitle(f"두 데이터가 같은 순서를 가리키는가 — 국적권별 지방 방문(설문) vs 지방 소비(카드)  (순위상관 {rho:.2f})")
savefig_card("fig2_7_1_nat_crosscheck", rect=(0,.05,1,.92))
rows = [{"국적권": k, "시군구": reg, "소비(억)": v/1e8, "그 국적 소비 중 비중%": v/d[d.nat7==k].VLM.sum()*100}
        for k in NATS for reg, v in d[d.nat7==k].groupby("SGG").VLM.sum().nlargest(10).items()]
t2 = pd.DataFrame(rows).round(1); t2.to_csv(TAB/"tab2_7_2_nat_top_regions.csv", index=False, encoding="utf-8-sig")
print("\n[국적권별 상위 5 시군구]\n", t2.groupby("국적권").head(5).to_string(index=False))

# ============ ② 시군구 4유형 (팀원 신카최종.py 절차 재계산) ============
# (1) 시군구별 카드 지표: 2024·2025 금액·건수, 증가율, 괴리(금액-건수 증가율 차 → 가맹점 변동 의심)
agg = d.groupby(["SGG","year"]).agg(VLM=("VLM","sum"), USEC=("USEC","sum")).reset_index()
v = agg.pivot(index="SGG", columns="year", values="VLM"); u = agg.pivot(index="SGG", columns="year", values="USEC")
M = pd.DataFrame({"금액24": v[2024], "금액25": v[2025], "건수24": u[2024], "건수25": u[2025]})
M["증가율"] = (M.금액25/M.금액24-1)*100; M["건수증가율"] = (M.건수25/M.건수24-1)*100; M["괴리"] = M.증가율 - M.건수증가율
M.round(1).to_csv(TAB/"tab2_7_0_sgg_card_metrics.csv", encoding="utf-8-sig")
print(f"\n[카드 시군구 지표] {len(M)}개 · 금액25 중앙 {M.금액25.median()/1e8:.1f}억 · 평균/중앙 {M.금액25.mean()/M.금액25.median():.1f}배 → 기준선은 중앙값")

# (2) 입장객: 시도 정식명 → 카드 약칭, 광주/전남 분리, 군위군 경북 통일 (팀원 norm_sgg 규칙)
SIDO = {"강원특별자치도":"강원","경기도":"경기","경상남도":"경남","경상북도":"경북","대구광역시":"대구","대전광역시":"대전","부산광역시":"부산",
        "서울특별시":"서울","세종특별자치시":"세종","울산광역시":"울산","인천광역시":"인천","전북특별자치도":"전북","제주특별자치도":"제주","충청남도":"충남","충청북도":"충북"}
GJ = {"동구","서구","남구","북구","광산구"}
def norm_site(f):
    f = f.copy()
    f["시도n"] = [("광주" if g in GJ else "전남") if s_=="전남광주통합특별시" else SIDO.get(s_, s_) for s_, g in zip(f.시도, f.군구)]
    f["군구n"] = f.군구.replace({"세종특별자치시":"세종", "통합창원시":"창원시"}); f["SGG"] = f.시도n + " " + f.군구n
    f.loc[f.SGG=="대구 군위군", ["시도n","SGG"]] = ["경북","경북 군위군"]; return f
assert SITE_XLSX.exists() and CLS_CSV.exists(), "입장객 xlsx / 관광지 분류표가 data/주요관광지점입장객/ 에 있어야 합니다"
raw = pd.read_excel(SITE_XLSX, dtype=str).rename(columns={"내/외국인":"구분"})
raw["n"] = pd.to_numeric(raw["인원"].astype(str).str.replace(",","", regex=False), errors="coerce")
raw = norm_site(raw)
cls = pd.read_csv(CLS_CSV, encoding="utf-8-sig")[["시도","군구","관광지","분류","전통역사"]]; cls["전통역사"] = cls.전통역사.astype(str).str.lower().eq("true")
n_site = raw[["시도","군구","관광지"]].drop_duplicates().shape[0]
print(f"[입장객] {len(raw):,}행 · 지점 {n_site:,}개 (분류표 {len(cls)}개) · 연도 {sorted(raw.연도.unique())}")
raw = raw.merge(cls, on=["시도","군구","관광지"], how="left"); raw["전통역사"] = raw.전통역사.fillna(False)
only_site = sorted(set(raw.SGG) - set(M.index)); print(f"입장객에만 있는 시군구: {len(only_site)}곳", only_site[:10] if only_site else "")
tr = raw[(raw.구분=="합계") & (raw.연도.astype(str)=="2025") & raw.전통역사]
SG = tr.groupby("SGG").agg(입장객25=("n","sum"), 지점수=("관광지","nunique")).reset_index()
print(f"전통·역사 지점 {tr[['시도','군구','관광지']].drop_duplicates().shape[0]}개 · 2025 입장객 {tr.n.sum()/1e6:.1f}백만 · 보유 시군구 {len(SG)}개")

# (3) 결합 → 각 축 중앙값으로 4유형
Wt = M.reset_index()[["SGG","금액25","금액24","증가율","건수증가율"]].merge(SG, on="SGG", how="inner"); Wt = Wt[Wt.입장객25 > 0].copy()
cx, cy = Wt.입장객25.median(), Wt.금액25.median()
Wt["유형"] = [LAB[(int(a>=cx), int(b>=cy))] for a, b in zip(Wt.입장객25, Wt.금액25)]
Wt["입장객_만"] = Wt.입장객25/1e4; Wt["소비액_억"] = Wt.금액25/1e8; src = "원자료 재계산"
Wt["시도"] = Wt.SGG.str.split(" ").str[0]; r, pr = pearsonr(np.log(Wt.입장객25), np.log(Wt.금액25))
print(f"\n[4유형] {src} · 시군구 {len(Wt)} · 기준선 입장객 {cx/1e4:.1f}만 / 소비 {cy/1e8:.1f}억 · log-log r={r:.3f} (p={pr:.2g})")
print(Wt.유형.value_counts().reindex(ORD).to_string())
Wt.sort_values(["유형","입장객25"], ascending=[True,False])[["SGG","시도","유형","입장객_만","소비액_억","증가율","지점수"]].round(1).to_csv(TAB/"tab2_7_3_sgg_types.csv", index=False, encoding="utf-8-sig")
ct = pd.crosstab(Wt.시도, Wt.유형).reindex(columns=ORD).fillna(0).astype(int); ct["계"] = ct.sum(axis=1)
ct.sort_values("계", ascending=False).to_csv(TAB/"tab2_7_4_sido_by_type.csv", encoding="utf-8-sig"); print("\n[시도 × 유형]\n", ct.sort_values("계", ascending=False).to_string())
summ = Wt.groupby("유형").agg(시군구수=("SGG","size"), 입장객중앙_만=("입장객25", lambda x: x.median()/1e4), 소비중앙_억=("금액25", lambda x: x.median()/1e8), 지점수합=("지점수","sum")).reindex(ORD).round(1)
summ.to_csv(TAB/"tab2_7_3b_type_summary.csv", encoding="utf-8-sig"); print("\n[유형별 요약]\n", summ.to_string())
edge = Wt[Wt.입장객25.between(cx*.9, cx*1.1) | Wt.금액25.between(cy*.9, cy*1.1)][["SGG","유형","입장객_만","소비액_억"]].round(1)
edge.to_csv(TAB/"tab2_7_3c_edge_cases.csv", index=False, encoding="utf-8-sig"); print(f"\n[경계 지역(중앙값 ±10%)] {len(edge)}곳 — 표본 변동 시 유형 이동 가능")

# 산점 (log-log, 사분면)
P = Wt.copy(); P["x"] = P.입장객25/1e4; P["y"] = P.금액25/1e8; X, Y = cx/1e4, cy/1e8
fig, ax = plt.subplots(figsize=(10, 7)); ax.set_xscale("log"); ax.set_yscale("log")
for k in ORD:
    s_ = P[P.유형==k]; ax.scatter(s_.x, s_.y, s=55, color=CT[k], alpha=.8, edgecolor="white", lw=.8, label=f"{k} ({len(s_)})")
    for _, rr in pd.concat([s_.nlargest(4, "입장객25"), s_.nlargest(2, "금액25")]).drop_duplicates("SGG").iterrows():
        ax.annotate(rr.SGG.split(" ")[1], (rr.x, rr.y), fontsize=7.5, color=CT[k], xytext=(3,3), textcoords="offset points")
ax.axvline(X, color="#333", lw=1.2); ax.axhline(Y, color="#333", lw=1.2)
ax.set_xlabel("전통·역사 관광지 입장객 (만 명, 2025, 로그)"); ax.set_ylabel("외국인 카드소비액 (억원, 2025, 로그)")
ax.set_title(f"전통·역사 관광 기반과 외국인 소비 ({len(Wt)}개 시군구) — 중앙값 {X:.1f}만 / {Y:.1f}억, r={r:.2f}")
ax.legend(fontsize=8.5, frameon=False, loc="upper left"); ax.grid(alpha=.15, which="both"); ax.spines[["top","right"]].set_visible(False)
savefig_card("fig2_7_2_sgg_scatter")

# B유형 막대
B = Wt[Wt.유형=="B 실적↑ 소비↓"].sort_values("입장객25").copy(); B["배수"] = B.입장객25/cx; B["비율"] = B.금액25/cy*100
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, max(5, .3*len(B)+1.5)), sharey=True); y = np.arange(len(B))
a1.barh(y, B.배수, .68, color="#5B7A8C"); a1.axvline(1, color="#333", ls="--", lw=1.2); a1.set_xlim(0, B.배수.max()*1.2)
for i, v in enumerate(B.배수): a1.text(v+.1, i, f"{v:.1f}배", va="center", fontsize=8.5)
a2.barh(y, B.비율, .68, color="#C9A063"); a2.axvline(100, color="#333", ls="--", lw=1.2); a2.set_xlim(0, 128)
for i, (v, amt) in enumerate(zip(B.비율, B.소비액_억)): a2.text(v+1.5, i, f"{v:.0f}% ({amt:.1f}억)", va="center", fontsize=8.5)
a1.set_yticks(y); a1.set_yticklabels(B.SGG, fontsize=9); a1.set_title(f"전통·역사 관광지 입장객 (중앙값 {cx/1e4:.1f}만 = 1배)"); a2.set_title(f"외국인 카드소비액 (중앙값 {cy/1e8:.1f}억 = 100%)")
for a in (a1, a2): a.spines[["top","right","left"]].set_visible(False)
plt.suptitle(f"B유형 {len(B)}곳 — 관광객은 중앙값을 웃돌지만 외국인 소비는 미치지 못한다"); savefig_card("fig2_7_3_typeB", rect=(0,.03,1,.95))

# 시도별 B·C 엇갈림
bc = ct.loc[(ct["B 실적↑ 소비↓"]>0)|(ct["C 실적↓ 소비↑"]>0), ["B 실적↑ 소비↓","C 실적↓ 소비↑"]].sort_values("B 실적↑ 소비↓")
fig, ax = plt.subplots(figsize=(8, 5.5)); yy = np.arange(len(bc))
ax.barh(yy, bc["B 실적↑ 소비↓"], color=CT["B 실적↑ 소비↓"], label="B 실적↑ 소비↓"); ax.barh(yy, -bc["C 실적↓ 소비↑"], color=CT["C 실적↓ 소비↑"], label="C 실적↓ 소비↑")
for i, (b_, c_) in enumerate(zip(bc["B 실적↑ 소비↓"], bc["C 실적↓ 소비↑"])):
    if b_: ax.text(b_+.15, i, str(b_), va="center", fontsize=9, color=CT["B 실적↑ 소비↓"])
    if c_: ax.text(-c_-.15, i, str(c_), va="center", ha="right", fontsize=9, color=CT["C 실적↓ 소비↑"])
ax.axvline(0, color="#333", lw=1.2); ax.set_yticks(yy); ax.set_yticklabels(bc.index); ax.set_xlabel("시군구 수"); ax.set_xticks(range(-9, 8, 2)); ax.set_xticklabels([str(abs(v)) for v in range(-9, 8, 2)])
ax.set_title("전통·역사 관광 기반과 외국인 소비의 지역 간 엇갈림: B는 지방에, C는 수도권·광역시에"); ax.legend(frameon=False, fontsize=9); ax.spines[["top","right"]].set_visible(False)
savefig_card("fig2_7_4_sido_BC")

# ============ ③ 관광지 유형별 지점 수 (공급) ============
sites = raw[raw.전통역사][["SGG","관광지","분류"]].drop_duplicates()
t5 = sites.groupby("분류").agg(지점수=("관광지","size"), 시군구수=("SGG","nunique")); t5["비중%"] = (t5.지점수/t5.지점수.sum()*100).round(1)
t5.to_csv(TAB/"tab2_7_5_site_types.csv", encoding="utf-8-sig"); print("\n[전통·역사 관광지 유형별 지점 수]\n", t5.to_string())
sites.groupby(["SGG","분류"]).size().unstack(fill_value=0).to_csv(TAB/"tab2_7_5b_sites_by_sgg.csv", encoding="utf-8-sig")        # 3장: 지점 수 비중
tr.groupby(["SGG","분류"]).n.sum().unstack(fill_value=0).to_csv(TAB/"tab2_7_5c_visitors_by_sgg.csv", encoding="utf-8-sig")        # 3장: 입장객 비중(민감도용)

# ============ 지도 (geopandas 있을 때만) ============
try:
    import geopandas as gpd, re
    URL = "https://raw.githubusercontent.com/southkorea/southkorea-maps/master/kostat/2018/json/skorea-municipalities-2018-geo.json"
    gdf = gpd.read_file(URL); SIDO_CD = {"11":"서울","21":"부산","22":"대구","23":"인천","24":"광주","25":"대전","26":"울산","29":"세종","31":"경기","32":"강원","33":"충북","34":"충남","35":"전북","36":"전남","37":"경북","38":"경남","39":"제주"}
    gdf["시도"] = gdf.code.str[:2].map(SIDO_CD); gdf["군구"] = gdf.name.apply(lambda nm: (re.match(r"^(.+?시)[가-힣]+구$", nm) or [None, nm])[1])
    gdf.loc[gdf.군구=="세종시","군구"] = "세종"; gdf["SGG"] = gdf.시도+" "+gdf.군구
    poly = gdf.dissolve(by="SGG", as_index=False)[["SGG","시도","군구","geometry"]]; poly.loc[poly.SGG=="인천 남구", ["군구","SGG"]] = ["미추홀구","인천 미추홀구"]
    mp = poly.merge(Wt[["SGG","유형"]], on="SGG", how="left")
    fig, ax = plt.subplots(figsize=(9, 10)); mp[mp.유형.isna()].plot(ax=ax, color="white", edgecolor="#ccc", linewidth=.35, hatch="///")
    for k in ORD: mp[mp.유형==k].plot(ax=ax, color=CT[k], edgecolor="white", linewidth=.4)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=CT[k], label=f"{k} ({(Wt.유형==k).sum()})") for k in ORD]+[Patch(facecolor="white", edgecolor="#ccc", hatch="///", label="분석 제외")], fontsize=9, frameon=False, loc="lower left")
    ax.axis("off"); ax.set_title("전통·역사 관광 기반과 외국인 소비 유형의 공간 분포"); savefig_card("fig2_7_5_map")
except Exception as e:
    print("\n지도 생략 (geopandas 미설치 또는 네트워크):", str(e)[:80])
print("\n2.7 완료: fig2_7_1~4(+5), tab2_7_1~5")
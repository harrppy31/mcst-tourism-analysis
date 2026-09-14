# -*- coding: utf-8 -*-
"""2.6 한류 계기 관광객은 어떤 조건에서 전통·역사 활동으로 이어지는가
   타깃 = 한류 계기 관광객 전체(h_motive=1). 전통 계기(trad_motive)는 필터가 아니라 설명변수.
   ① 규모: 2×2 세그먼트, 타깃 깔때기(한류 계기 → 전통 미참여 → 단기 체류), 전통계기 有/無 참여율
   ② 한류를 연결고리로 쓸 근거(전체 표본): 참여 ~ 한류계기 + 전통계기 + DEMO, 활동별 고려·참여 OR + 단순 vs 조정
   ③ 타깃 안에서 누가 이어지나: 한류 계기 관광객만, 참여 ~ 전통계기 + log체류 + DEMO (전체·활동별), 조정확률
   ④ 시간 조건(타깃 내부): 체류구간별 참여율, log체류 OR, 조정확률 곡선
   ⑤ 결합 정도(타깃 내부): 한류 장소방문 × 전통활동 lift (전체 표본은 참고)
   부록: 전체 표본 한류계기 × log체류 상호작용(배경), 한류 계기 vs 장소방문 변수 비교
   tab2_6_1 2×2 / tab2_6_1b 타깃 내 전통계기별 / tab2_6_2 전체표본 활동별 OR / tab2_6_2b 단순 vs 조정 / tab2_6_3 타깃 내부 OR
   tab2_6_3b 타깃 내부 조정확률 / tab2_6_4 체류구간 / tab2_6_4b 곡선 / tab2_6_5 깔때기 / tab2_6_6 lift
   fig2_6_1 활동별 OR 덤벨(전체) / fig2_6_2 깔때기 / fig2_6_3 단순 vs 조정 / fig2_6_4 타깃 내부 OR 포레스트 / fig2_6_5 체류 곡선 / fig2_6_6 lift"""
from common import *
from regtools import fit_logit, or_table, model_info, adj_prob
import patsy

df = load_all(); df["part_any"] = df.part_trad_any
d25 = df[df.year==2025].copy(); tgt = df[df.h_motive==1].copy(); tgt25 = d25[d25.h_motive==1]
print(f"타깃(한류 계기) 표본: {len(tgt):,}명 (2024 {int((tgt.year==2024).sum()):,} / 2025 {int((tgt.year==2025).sum()):,}), 2025 가중 {tgt25[W].sum()/1e4:,.0f}만")

# ============ ① 규모 ============
d25["seg"] = np.select([(d25.h_motive==1)&(d25.trad_motive==0), (d25.h_motive==0)&(d25.trad_motive==1), (d25.h_motive==1)&(d25.trad_motive==1)],
                       ["한류만", "전통만", "둘 다"], default="둘 다 아님")
rows = []
for s in ["한류만", "둘 다", "전통만", "둘 다 아님"]:
    g = d25[d25.seg==s]; r = {"세그먼트": s, "규모(만명)": g[W].sum()/1e4, "구성비(%)": g[W].sum()/d25[W].sum()*100}
    for c in TRAD: r[f"{NAME[c]} 참여율(%)"] = wm(g[f"part_{c}"], g[W])*100
    r["전통 하나라도 참여(%)"] = wm(g.part_any, g[W])*100; rows.append(r)
tab1 = pd.DataFrame(rows).round(1); tab1.to_csv(TAB/"tab2_6_1_segments_2x2.csv", index=False, encoding="utf-8-sig"); print("\n[2×2 세그먼트]\n", tab1)
tab1b = tgt25.groupby("trad_motive").apply(lambda g: pd.Series({"규모(만명)": g[W].sum()/1e4, "전통 참여율(%)": wm(g.part_any, g[W])*100,
        "평균 체류(일)": wm(g.stay, g[W]), "5일 이하 비중(%)": wm(g.stay<=5, g[W])*100})).rename(index={0:"전통 계기 없음", 1:"전통 계기 있음"}).round(1)
tab1b.loc["한류 계기 전체"] = [tgt25[W].sum()/1e4, wm(tgt25.part_any, tgt25[W])*100, wm(tgt25.stay, tgt25[W]), wm(tgt25.stay<=5, tgt25[W])*100]
tab1b = tab1b.round(1); tab1b.to_csv(TAB/"tab2_6_1b_target_by_trad.csv", encoding="utf-8-sig"); print("\n[타깃 내 전통계기별]\n", tab1b)
c1 = d25.h_motive==1; c2 = c1&(d25.part_any==0); c3 = c2&(d25.stay<=5)
tab5 = pd.DataFrame({"단계": ["여가목적 방한객", "한류 계기 관광객 (타깃)", "그중 전통 활동 미참여", "그중 5일 이하 체류"],
                     "규모(만명)": [d25[W].sum(), d25[c1][W].sum(), d25[c2][W].sum(), d25[c3][W].sum()]})
tab5["규모(만명)"] = (tab5["규모(만명)"]/1e4).round(0); tab5["전체 대비(%)"] = (tab5["규모(만명)"]/tab5["규모(만명)"].iloc[0]*100).round(1)
tab5.to_csv(TAB/"tab2_6_5_target_funnel.csv", index=False, encoding="utf-8-sig"); print("\n[타깃 깔때기]\n", tab5)
fig, ax = plt.subplots(figsize=(7.5, 3.4)); ax.barh(tab5.단계[::-1], tab5["규모(만명)"][::-1], color=["#8e44ad","#b07cc6","#d2b4de","#d5d8dc"])
for i, (v, p) in enumerate(zip(tab5["규모(만명)"][::-1], tab5["전체 대비(%)"][::-1])): ax.text(v+15, i, f"{v:,.0f}만 ({p:.0f}%)", va="center", fontsize=9)
ax.set_xlim(0, tab5["규모(만명)"].max()*1.28); ax.set_xlabel("2025년 가중 인원(만 명)"); ax.set_title("타깃 규모: 한류 계기 관광객 → 전통 활동 미참여 → 단기 체류")
ax.spines[["top","right"]].set_visible(False); savefig("fig2_6_2_target_funnel")

# ============ ② 한류를 연결고리로 쓸 근거 — 전체 표본, 전통계기 통제 ============
rows, info = [], []
for c in TRAD:
    for stage, y in [("고려", f"cons_{c}"), ("참여", f"part_{c}")]:
        m = fit_logit(f"{y} ~ h_motive + trad_motive + {DEMO}", df); t = or_table(m)
        rows.append({"활동": NAME[c], "단계": stage, "한류계기 OR": t.loc["한류 계기","OR"], "lo": t.loc["한류 계기","lo"], "hi": t.loc["한류 계기","hi"], "p": t.loc["한류 계기","p"],
                     "표기": t.loc["한류 계기","표기"], "전통계기 OR 표기": t.loc["전통 계기","표기"]}); info.append({"모형": f"전체 {NAME[c]} {stage}", **model_info(m)})
for stage, y, frame in [("고려", "cons_any", df), ("참여", "part_any", df), ("고려→참여 전환", "conv", df[df.cons_any==1])]:
    m = fit_logit(f"{y} ~ h_motive + trad_motive + {DEMO}", frame); t = or_table(m)
    rows.append({"활동": "전통 활동 전체", "단계": stage, "한류계기 OR": t.loc["한류 계기","OR"], "lo": t.loc["한류 계기","lo"], "hi": t.loc["한류 계기","hi"], "p": t.loc["한류 계기","p"],
                 "표기": t.loc["한류 계기","표기"], "전통계기 OR 표기": t.loc["전통 계기","표기"]}); info.append({"모형": f"전체 {stage}", **model_info(m)})
tab2 = pd.DataFrame(rows).round(3); tab2.to_csv(TAB/"tab2_6_2_full_sample_or.csv", index=False, encoding="utf-8-sig")
print("\n[전체 표본: 전통계기 통제 후 한류계기 OR]\n", tab2[["활동","단계","표기","전통계기 OR 표기"]].to_string(index=False))
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.axvline(1, color="k", lw=.8, ls="--")
for i, c in enumerate(TRAD):
    a = NAME[c]; c_ = tab2[(tab2.활동==a)&(tab2.단계=="고려")]["한류계기 OR"].iloc[0]; p_ = tab2[(tab2.활동==a)&(tab2.단계=="참여")]["한류계기 OR"].iloc[0]
    ax.hlines(i, c_, p_, color="#95a5a6", lw=2); ax.plot(c_, i, "o", color="#bdc3c7", ms=10, label="고려(여행 계획)" if i==0 else None); ax.plot(p_, i, "o", color="#8e44ad", ms=10, label="참여(현장)" if i==0 else None)
    ax.text(c_, i+.25, f"{c_:.2f}", ha="center", fontsize=9, color="#7f8c8d"); ax.text(p_, i+.25, f"{p_:.2f}", ha="center", fontsize=9, color="#8e44ad", fontweight="bold")
ax.set_yticks(range(3)); ax.set_yticklabels([NAME[c] for c in TRAD]); ax.set_ylim(-.6, 2.7); ax.set_xlabel("한류 계기의 오즈비 (전체 표본 · 전통 계기와 인구구성 통제)")
ax.set_title("전통 계기와 별개로, 한류 계기는 세 활동 모두에서 현장 참여와 양의 연관"); ax.legend(fontsize=8, loc="lower right", frameon=False); ax.spines[["top","right"]].set_visible(False)
savefig("fig2_6_1_or_consider_vs_participate")
m = fit_logit(f"part_any ~ h_motive + trad_motive + {DEMO}", df)
raw = {h: wm(df.loc[df.h_motive==h, "part_any"], df.loc[df.h_motive==h, W])*100 for h in (0,1)}; adj = {h: adj_prob(m, df, "h_motive", h) for h in (0,1)}
tab2b = pd.DataFrame({"단순 비교": raw, "표준화 조정 후": adj}).rename(index={0:"한류계기 無", 1:"한류계기 有"}).round(1); tab2b.to_csv(TAB/"tab2_6_2b_raw_vs_adjusted.csv", encoding="utf-8-sig")
print("\n[전체 표본 단순 vs 조정]\n", tab2b)
ax = tab2b.T.plot(kind="bar", figsize=(6.5, 4.2), rot=0, color=["#95a5a6", "#8e44ad"], width=.6)
for c in ax.containers: ax.bar_label(c, fmt="%.1f", fontsize=9)
ax.set_title("단순 비교에선 낮고, 전통 계기·국적 등을 표준화하면 높다 (전체 표본)"); ax.set_ylabel("전통 활동 참여율(%)"); ax.legend(fontsize=8, frameon=False); ax.spines[["top","right"]].set_visible(False)
savefig("fig2_6_3_raw_vs_adjusted")

# ============ ③ 타깃 내부: 누가 이어지나 ============
RHS = f"trad_motive + log_stay_c + {DEMO}"; fits = {}; rows = []
for lab, y in [("전통 활동 전체", "part_any")] + [(NAME[c], f"part_{c}") for c in TRAD]:
    m = fit_logit(f"{y} ~ {RHS}", tgt); fits[lab] = m; t = or_table(m).drop("절편")
    for k, r in t.iterrows(): rows.append({"종속": lab, "항": k, "OR": r.OR, "lo": r.lo, "hi": r.hi, "p": r.p, "표기": r.표기})
    info.append({"모형": f"타깃 {lab}", **model_info(m)})
tab3 = pd.DataFrame(rows).round(3); tab3.to_csv(TAB/"tab2_6_3_target_or.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(info).to_csv(TAB/"tab2_6_2c_model_info.csv", index=False, encoding="utf-8-sig")
print("\n[타깃 내부 OR — 전통 활동 전체]\n", tab3[tab3.종속=="전통 활동 전체"][["항","표기"]].to_string(index=False)); print("\n[모형 정보]\n", pd.DataFrame(info).to_string(index=False))
sel = ["전통 계기", "log(체류일수), 중심화", "첫방문 (vs 재방문)", "여행형태: 단체", "여행형태: 에어텔", "국적: 중국", "국적: 대만·홍콩", "국적: 동남아", "국적: 미주", "국적: 유럽", "연령: 20대", "연령: 30대", "2025년 (vs 2024)"]
fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
for ax, lab in zip(axes, ["전통 활동 전체"] + [NAME[c] for c in TRAD]):
    t = tab3[tab3.종속==lab].set_index("항").reindex(sel); ax.axvline(1, color="gray", lw=1, ls="--")
    for i, (k, r) in enumerate(t.iterrows()):
        col = ("#c0392b" if r.OR>1 else "#2980b9") if r.p<.05 else "#bdc3c7"; ax.plot([r.lo, r.hi], [i, i], color=col, lw=2); ax.plot(r.OR, i, "o", color=col, ms=6)
        ax.text(r.hi*1.05, i, f"{r.OR:.2f}", va="center", fontsize=7.5)
    ax.set_xscale("log"); ax.set_yticks(range(len(sel))); ax.set_yticklabels(sel, fontsize=8); ax.invert_yaxis(); ax.set_title(lab, fontsize=10); ax.spines[["top","right"]].set_visible(False)
plt.suptitle("한류 계기 관광객 안에서 전통·역사 활동 참여와 관련된 조건 (오즈비, 로그축; 기준 일본·재방문·개별·남성·60대 이상·2024)")
savefig("fig2_6_4_target_forest", rect=(0,.04,1,.92))
rows = []
for lab, m in fits.items():
    for k in NATS: rows.append({"종속": lab, "구분": "국적권", "범주": k, "조정확률%": adj_prob(m, tgt, "nat_grp", k)})
    for v, l in [(0,"전통 계기 없음"), (1,"전통 계기 있음")]: rows.append({"종속": lab, "구분": "전통 계기", "범주": l, "조정확률%": adj_prob(m, tgt, "trad_motive", v)})
    for k in ["개별","에어텔","단체"]: rows.append({"종속": lab, "구분": "여행형태", "범주": k, "조정확률%": adj_prob(m, tgt, "TYPl", k)})
    for v, l in [(1,"첫방문"), (0,"재방문")]: rows.append({"종속": lab, "구분": "방문이력", "범주": l, "조정확률%": adj_prob(m, tgt, "first_visit", v)})
tab3b = pd.DataFrame(rows).pivot_table(index=["구분","범주"], columns="종속", values="조정확률%", sort=False).round(1)
tab3b.to_csv(TAB/"tab2_6_3b_target_adjusted.csv", encoding="utf-8-sig"); print("\n[타깃 내부 조정확률(%)]\n", tab3b)

# ============ ④ 시간 조건(타깃 내부) ============
tgt["bin"] = pd.cut(tgt.stay, [0,3,5,7,999], labels=["1~3일","4~5일","6~7일","8일 이상"])
tab4 = tgt.groupby(["bin","trad_motive"], observed=True).apply(lambda g: wm(g.part_any, g[W])*100).unstack().round(1); tab4.columns = ["전통 계기 없음","전통 계기 있음"]
tab4["한류 계기 전체"] = tgt.groupby("bin", observed=True).apply(lambda g: wm(g.part_any, g[W])*100).round(1)
tab4.to_csv(TAB/"tab2_6_4_stay_bins_target.csv", encoding="utf-8-sig"); print("\n[타깃 내부 체류구간별 참여율]\n", tab4)
m_any = fits["전통 활동 전체"]; mu = wm(df.loc[df.log_stay.notna(),"log_stay"], df.loc[df.log_stay.notna(), W])
days = np.arange(1, 15); rhs = m_any._formula.split("~",1)[1]; dinfo = patsy.dmatrix(rhs, tgt, return_type="dataframe").design_info
beta = m_any.params.values; cov = m_any.cov_params().values; draws = np.random.default_rng(0).multivariate_normal(beta, cov, size=300); wts = tgt[W].values
Xm = [patsy.build_design_matrices([dinfo], tgt.assign(log_stay_c=np.log(dd)-mu))[0] for dd in days]
pc = lambda b: np.array([np.average(1/(1+np.exp(-(X @ b))), weights=wts)*100 for X in Xm])
base = pc(beta); boots = np.array([pc(b) for b in draws])
tab4b = pd.DataFrame({"체류일": days, "조정확률%": base, "lo": np.percentile(boots, 2.5, axis=0), "hi": np.percentile(boots, 97.5, axis=0)}).round(1)
tab4b.to_csv(TAB/"tab2_6_4b_stay_curve_target.csv", index=False, encoding="utf-8-sig"); print("\n[타깃 내부 체류일수별 조정확률]\n", tab4b[tab4b.체류일.isin([1,3,5,7,10,14])].to_string(index=False))
fig, ax = plt.subplots(figsize=(6.5, 4)); ax.plot(days, base, color="#8e44ad", lw=2); ax.fill_between(days, tab4b.lo, tab4b.hi, color="#8e44ad", alpha=.15)
for dd in (3,5,7,10): ax.annotate(f"{base[dd-1]:.0f}%", (dd, base[dd-1]), xytext=(0,8), textcoords="offset points", ha="center", fontsize=9)
ax.set_xlabel("체류일수"); ax.set_ylabel("전통 활동 조정 참여확률(%)"); ax.set_title("한류 계기 관광객의 체류일수별 조정 예측확률 (95% CI)")
ax.spines[["top","right"]].set_visible(False); savefig("fig2_6_5_stay_curve_target")

# ============ ⑤ 결합 정도: lift (타깃 내부 본, 전체 참고) ============
def lift_tab(d, label):
    def wp(mask): return d.loc[mask, W].sum()/d[W].sum()
    rows = []
    for a, b in [(5,6),(5,7),(6,7),(8,5),(8,6),(8,7)]:
        pA, pB = wp(d[f"part_{a}"]==1), wp(d[f"part_{b}"]==1); pAB = wp((d[f"part_{a}"]==1)&(d[f"part_{b}"]==1))
        rows.append({"표본": label, "쌍": f"{ACT[a]} × {ACT[b]}", "lift": pAB/(pA*pB), "구분": "전통 활동 간" if a!=8 else "한류 장소 × 전통"})
    return pd.DataFrame(rows)
tab6 = pd.concat([lift_tab(tgt, "한류 계기 관광객"), lift_tab(tgt[tgt.year==2024], "한류 계기 2024"), lift_tab(tgt[tgt.year==2025], "한류 계기 2025"), lift_tab(df, "전체(참고)")]).round(2)
tab6.to_csv(TAB/"tab2_6_6_lift.csv", index=False, encoding="utf-8-sig"); print("\n[lift]\n", tab6.pivot(index="쌍", columns="표본", values="lift").to_string())
lfs = tab6[tab6.표본=="한류 계기 관광객"].sort_values("lift")
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.axvline(1, color="k", lw=.8, ls="--")
for i, r in enumerate(lfs.itertuples()):
    col = "#c0392b" if r.구분=="전통 활동 간" else "#95a5a6"; ax.hlines(i, 1, r.lift, color=col, lw=2); ax.plot(r.lift, i, "o", color=col, ms=8)
    ax.text(r.lift+(.04 if r.lift>=1 else -.04), i, f"{r.lift:.2f}", va="center", ha="left" if r.lift>=1 else "right", fontsize=9)
ax.set_yticks(range(len(lfs))); ax.set_yticklabels(lfs["쌍"], fontsize=8.5); ax.set_xlabel("lift — 1보다 크면 같은 여행에서 함께 소비 (동시 선택 정도, 인과 아님)")
ax.set_title("한류 계기 관광객 안에서도 한류 장소와 전통·역사 장소는 함께 소비되지 않는다"); ax.spines[["top","right"]].set_visible(False); savefig("fig2_6_6_lift")

# ============ 부록: 배경 분석 ============
ss = df.dropna(subset=["stay"]); mi = fit_logit(f"part_any ~ h_motive * log_stay_c + trad_motive + {DEMO}", ss)
or_table(mi).loc[["한류 계기","log(체류일수), 중심화","한류 계기 × log(체류)","전통 계기"]].round(3).to_csv(TAB/"tabA_6a_interaction_full.csv", encoding="utf-8-sig")
rows = []
for var, label in [("h_motive","한류 계기"), ("part_8","한류 장소방문")]:
    for stage, y, frame in [("전통 고려","cons_any",df), ("고려→참여 전환","conv",df[df.cons_any==1]), ("전통 참여","part_any",df)]:
        t = or_table(fit_logit(f"{y} ~ {var} + trad_motive + {DEMO}", frame)).loc[label]; rows.append({"변수": label, "단계": stage, "OR": t.OR, "p": t.p, "표기": t.표기})
pd.DataFrame(rows).round(3).to_csv(TAB/"tabA_6b_motive_vs_visit.csv", index=False, encoding="utf-8-sig")
print("\n[부록: 전체 표본 상호작용]\n", or_table(mi).loc[["한류 계기","한류 계기 × log(체류)"]][["OR","p"]].round(3))
print("\n2.6 완료: fig2_6_1~6, tab2_6_1~6, tabA_6a/6b")
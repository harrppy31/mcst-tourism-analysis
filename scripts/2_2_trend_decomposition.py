# -*- coding: utf-8 -*-
"""2.2 참여율 하락은 착시인가: 추세 + 구성효과 분해(shift-share) + 첫방문 강건성 + 체류 통제
   tab2_2_1 참여율 / tab2_2_2 분해(2변수·3변수, 공통셀 coverage) / tab2_2_3 첫방문 / tab2_2_4 체류 추이 / tab2_2_4b 체류 통제 연도효과
   fig2_2_1 기울기 / fig2_2_2 16활동 증감 / fig2_2_3 워터폴"""
from common import *
from regtools import fit_logit, or_table, model_info

df = load_all()

# ---- 표 2-2-1 & 그림 2-2-1 ----
rates = df.groupby("year").apply(lambda g: pd.Series({ACT[c]: wm(g[f"part_{c}"], g[W])*100 for c in ACT}))
rates.round(2).T.to_csv(TAB/"tab2_2_1_participation.csv", encoding="utf-8-sig")
print("[참여율(%)]\n", rates[[ACT[c] for c in KEY]].round(1).T)
fig, ax = plt.subplots(figsize=(7,5.2))
CMAP = {ACT[5]:"#c0392b", ACT[6]:"#e67e22", ACT[7]:"#2980b9", ACT[8]:"#8e44ad"}
for a in [ACT[c] for c in KEY]:
    v = rates[a]; ax.plot([2024,2025], v, marker="o", lw=2.5, color=CMAP[a])
    ax.text(2023.93, v[2024], f"{a}  {v[2024]:.1f}", ha="right", va="center", fontsize=9, color=CMAP[a])
    ax.text(2025.07, v[2025], f"{v[2025]:.1f} ({v[2025]-v[2024]:+.1f})", va="center", fontsize=9, color=CMAP[a])
ax.set_xlim(2023.2, 2025.9); ax.set_xticks([2024,2025]); ax.set_ylabel("%")
ax.set_title("핵심 활동 가중 참여율 추이 (2024→2025)"); ax.spines[["top","right"]].set_visible(False)
savefig("fig2_2_1_rates")

# ---- 그림 2-2-2: 16개 활동 증감 ----
chg = (rates.loc[2025] - rates.loc[2024]).sort_values()
colors = ["crimson" if a in [ACT[5],ACT[6],ACT[7]] else ("#8e44ad" if a==ACT[8] else "lightgray") for a in chg.index]
fig, ax = plt.subplots(figsize=(8,6)); ax.barh(chg.index, chg.values, color=colors); ax.axvline(0, color="k", lw=.8)
for i,(a,v) in enumerate(chg.items()):
    ax.text(v+(.08 if v>=0 else -.08), i, f"{v:+.1f}", va="center", ha="left" if v>=0 else "right", fontsize=8)
ax.set_title("활동별 참여율 증감 2024→2025 (%p)"); savefig("fig2_2_2_change")

# ---- 표 2-2-2 & 그림 2-2-3: shift-share 분해 ----
# 2024 셀 구성비 × 2025 셀별 참여율 = "구성이 그대로였다면"의 2025 참여율(cf)
# 행동변화 = cf − r0, 구성효과 = r1 − cf. 두 해에 모두 있는 셀만 쓰고 coverage(보존된 2024 가중치 비중)를 기록.
def decomp(code, cells):
    d0, d1 = df[df.year==2024], df[df.year==2025]; p = f"part_{code}"
    r0, r1 = wm(d0[p], d0[W]), wm(d1[p], d1[W])
    sh0 = d0.groupby(cells)[W].sum()/d0[W].sum()
    rt1 = d1.groupby(cells)[[p, W]].apply(lambda g: wm(g[p], g[W]))
    com = sh0.index.intersection(rt1.index)
    cf = (sh0[com]*rt1[com]).sum()/sh0[com].sum()
    return pd.Series({"총변화":(r1-r0)*100, "순수행동변화":(cf-r0)*100, "구성효과":(r1-cf)*100,
                      "행동변화비중%": (cf-r0)/(r1-r0)*100 if r1!=r0 else np.nan,
                      "공통셀 coverage%": sh0[com].sum()*100, "셀 수": len(com)})
dec3 = pd.DataFrame({ACT[c]: decomp(c, ["nat_grp","first_visit","TYPl"]) for c in KEY}).T
dec2 = pd.DataFrame({ACT[c]: decomp(c, ["nat_grp","first_visit"]) for c in KEY}).T
pd.concat({"2변수(국적권x초재방문)": dec2, "3변수(국적권x초재방문x여행형태)": dec3}).round(2).to_csv(TAB/"tab2_2_2_decomposition.csv", encoding="utf-8-sig")
print("\n[분해 2변수(%p)]\n", dec2.round(2), "\n\n[분해 3변수(%p)]\n", dec3.round(2))

fig, axes = plt.subplots(1, 2, figsize=(10,4.6))
for ax, c in zip(axes, [5, 6]):
    a = ACT[c]; r24, r25 = rates.loc[2024,a], rates.loc[2025,a]; comp, beh = dec2.loc[a,"구성효과"], dec2.loc[a,"순수행동변화"]
    xs = ["2024\n참여율","구성효과","행동변화","2025\n참여율"]
    ax.bar(xs[0], r24, color="#95a5a6"); ax.bar(xs[1], comp, bottom=r24, color="#f5b7b1")
    ax.bar(xs[2], beh, bottom=r24+comp, color="#c0392b"); ax.bar(xs[3], r25, color="#2c3e50")
    for x, y0, dv in [(1, r24, comp), (2, r24+comp, beh)]:
        ax.plot([x-1+.4, x-.4], [y0, y0], color="gray", lw=.8, ls=":")
        ax.text(x, y0+dv/2, f"{dv:+.1f}", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(0, r24+.6, f"{r24:.1f}", ha="center", fontsize=9); ax.text(3, r25+.6, f"{r25:.1f}", ha="center", fontsize=9)
    ax.plot([2.4, 2.6], [r25, r25], color="gray", lw=.8, ls=":"); ax.set_title(a, fontsize=11); ax.set_ylim(0, r24*1.18); ax.set_ylabel("%")
plt.suptitle("참여율 하락의 분해: 구성효과는 작고, 행동 변화가 하락을 주도 (%p)")
savefig("fig2_2_3_decomposition", rect=(0,.05,1,.93))

# ---- 표 2-2-3: 첫방문자 한정 ----
fv = df[df.first_visit==1]
rob = pd.DataFrame({y: {ACT[c]: wm(fv[fv.year==y][f"part_{c}"], fv[fv.year==y][W])*100 for c in KEY} for y in (2024,2025)})
rob["증감(%p)"] = rob[2025]-rob[2024]
rob.round(2).to_csv(TAB/"tab2_2_3_firstvisit_robust.csv", encoding="utf-8-sig"); print("\n[첫방문 강건성(%)]\n", rob.round(1))

# ---- 표 2-2-4: 체류기간 추이 + 체류 통제 후 연도효과 (전통문화체험 고려자의 미실행) ----
st = pd.DataFrame({y: {"가중평균 체류(일)": wm(df[df.year==y].stay.dropna(), df[df.year==y].loc[df[df.year==y].stay.notna(), W]),
                       "5일이하 비중(%)": wm((df[df.year==y].stay<=5).astype(int), df[df.year==y][W])*100} for y in (2024,2025)}).T.round(2)
d6 = df[(df.cons_6==1) & df.stay.notna()].copy(); d6["fail6"] = (d6.part_6==0).astype(int)
m_a = fit_logit(f"fail6 ~ {DEMO}", d6); m_b = fit_logit(f"fail6 ~ {DEMO} + log_stay_c", d6)
ta, tb = or_table(m_a), or_table(m_b)
mech = pd.DataFrame({"모형": ["체류 미통제", "체류 통제"],
                     "2025년 OR": [ta.loc["2025년 (vs 2024)","OR"], tb.loc["2025년 (vs 2024)","OR"]],
                     "2025년 p":  [ta.loc["2025년 (vs 2024)","p"],  tb.loc["2025년 (vs 2024)","p"]],
                     "log(체류) OR": [np.nan, tb.loc["log(체류일수), 중심화","OR"]], "log(체류) p": [np.nan, tb.loc["log(체류일수), 중심화","p"]],
                     "n": [model_info(m_a)["n"], model_info(m_b)["n"]], "사건수": [model_info(m_a)["사건수"], model_info(m_b)["사건수"]]}).round(3)
st.to_csv(TAB/"tab2_2_4_stay_trend.csv", encoding="utf-8-sig"); mech.to_csv(TAB/"tab2_2_4b_stay_control.csv", index=False, encoding="utf-8-sig")
print("\n[체류기간 추이]\n", st, "\n\n[전통문화체험 미실행: 체류 통제 전후 연도효과]\n", mech)
print("\n2.2 완료: fig2_2_1~3, tab2_2_1~4")

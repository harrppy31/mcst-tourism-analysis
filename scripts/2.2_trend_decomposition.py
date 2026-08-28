# -*- coding: utf-8 -*-
"""2.2 참여율 하락의 실체: 추세 + 구성효과 분해 + 첫방문 강건성"""
from common import *

df = load_all()

# ---- 표 2-2-1 & 그림 2-2-1: 핵심 활동 참여율 (묶은 세로 막대) ----
rates = df.groupby("year").apply(
    lambda g: pd.Series({ACT[c]: wm(g[f"part_{c}"], g[W])*100 for c in ACT}))
rates.round(2).T.to_csv(TAB/"tab2_2_1_participation.csv", encoding="utf-8-sig")
print("[참여율(%)]\n", rates[[ACT[c] for c in KEY]].round(1).T)

# 기울기 꺾은선(slope chart): 두 시점 추이 비교의 실무 표준
fig, ax = plt.subplots(figsize=(7,5.2))
CMAP = {ACT[5]:"#c0392b", ACT[6]:"#e67e22", ACT[7]:"#2980b9", ACT[8]:"#8e44ad"}
for a in [ACT[c] for c in KEY]:
    v = rates[a]
    ax.plot([2024,2025], v, marker="o", lw=2.5, color=CMAP[a])
    ax.text(2023.93, v[2024], f"{a}  {v[2024]:.1f}", ha="right", va="center", fontsize=9, color=CMAP[a])
    ax.text(2025.07, v[2025], f"{v[2025]:.1f} ({v[2025]-v[2024]:+.1f})", va="center", fontsize=9, color=CMAP[a])
ax.set_xlim(2023.2, 2025.9); ax.set_xticks([2024,2025]); ax.set_ylabel("%")
ax.set_title("핵심 활동 가중 참여율 추이 (2024→2025)")
ax.spines[["top","right"]].set_visible(False)
caption(fig); plt.tight_layout(rect=[0,.04,1,1])
plt.savefig(FIG/"fig2_2_1_rates.png", dpi=150); plt.close()

# ---- 그림 2-2-2: 16개 활동 증감 (가로 막대) ----
chg = (rates.loc[2025] - rates.loc[2024]).sort_values()
colors = ["crimson" if a in [ACT[5],ACT[6],ACT[7]] else
          ("#8e44ad" if a==ACT[8] else "lightgray") for a in chg.index]
fig, ax = plt.subplots(figsize=(8,6))
ax.barh(chg.index, chg.values, color=colors); ax.axvline(0, color="k", lw=.8)
for i,(a,v) in enumerate(chg.items()):
    ax.text(v+(.08 if v>=0 else -.08), i, f"{v:+.1f}", va="center",
            ha="left" if v>=0 else "right", fontsize=8)
ax.set_title("활동별 참여율 증감 2024→2025 (%p)")
caption(fig); plt.tight_layout(rect=[0,.04,1,1])
plt.savefig(FIG/"fig2_2_2_change.png", dpi=150); plt.close()

# ---- 표 2-2-2 & 그림 2-2-3: 구성효과 분해 (묶은 막대) ----
def decomp(code, cells):
    d0, d1 = df[df.year==2024], df[df.year==2025]
    p = f"part_{code}"
    r0, r1 = wm(d0[p], d0[W]), wm(d1[p], d1[W])
    sh0 = d0.groupby(cells)[W].sum()/d0[W].sum()
    rt1 = d1.groupby(cells)[[p, W]].apply(lambda g: wm(g[p], g[W]))
    com = sh0.index.intersection(rt1.index)
    cf = (sh0[com]*rt1[com]).sum()/sh0[com].sum()
    return pd.Series({"총변화":(r1-r0)*100, "순수행동변화":(cf-r0)*100, "구성효과":(r1-cf)*100})

dec3 = pd.DataFrame({ACT[c]: decomp(c, ["nat_grp","first_visit","TYP"]) for c in KEY}).T
dec2 = pd.DataFrame({ACT[c]: decomp(c, ["nat_grp","first_visit"]) for c in KEY}).T
pd.concat({"3변수(국적권x초재방문x여행형태)": dec3, "2변수(국적권x초재방문)": dec2}
          ).round(2).to_csv(TAB/"tab2_2_2_decomposition.csv", encoding="utf-8-sig")
print("\n[분해(2변수, %p)]\n", dec2.round(2))

# 워터폴: 하락 2대 활동의 분해 (2024 수준 → 구성효과 → 행동변화 → 2025 수준)
fig, axes = plt.subplots(1, 2, figsize=(10,4.6))
for ax, c in zip(axes, [5, 6]):
    a = ACT[c]
    r24, r25 = rates.loc[2024,a], rates.loc[2025,a]
    comp, beh = dec2.loc[a,"구성효과"], dec2.loc[a,"순수행동변화"]
    xs = ["2024\n참여율","구성효과","행동변화","2025\n참여율"]
    ax.bar(xs[0], r24, color="#95a5a6")
    ax.bar(xs[1], comp, bottom=r24, color="#f5b7b1")
    ax.bar(xs[2], beh, bottom=r24+comp, color="#c0392b")
    ax.bar(xs[3], r25, color="#2c3e50")
    for x, y0, dv in [(1, r24, comp), (2, r24+comp, beh)]:
        ax.plot([x-1+.4, x-.4], [y0, y0], color="gray", lw=.8, ls=":")
        ax.text(x, y0+dv/2, f"{dv:+.1f}", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(0, r24+.6, f"{r24:.1f}", ha="center", fontsize=9)
    ax.text(3, r25+.6, f"{r25:.1f}", ha="center", fontsize=9)
    ax.plot([2.4, 2.6], [r25, r25], color="gray", lw=.8, ls=":")
    ax.set_title(a, fontsize=11); ax.set_ylim(0, r24*1.18); ax.set_ylabel("%")
plt.suptitle("참여율 하락의 분해: 구성효과는 작고, 행동 변화가 하락을 주도 (%p)")
caption(fig); plt.tight_layout(rect=[0,.05,1,.93])
plt.savefig(FIG/"fig2_2_3_decomposition.png", dpi=150); plt.close()

# ---- 표 2-2-3: 첫방문자 한정 강건성 ----
fv = df[df.first_visit==1]
rob = pd.DataFrame({y: {ACT[c]: wm(fv[fv.year==y][f"part_{c}"], fv[fv.year==y][W])*100
                        for c in KEY} for y in (2024,2025)})
rob["증감(%p)"] = rob[2025]-rob[2024]
rob.round(2).to_csv(TAB/"tab2_2_3_firstvisit_robust.csv", encoding="utf-8-sig")
print("\n[첫방문 강건성(%)]\n", rob.round(1))
print("\n2.2 완료: fig2_2_1~3, tab2_2_1~3")

# ---- 표 2-2-4: 체재기간 추이와 전환실패 기제 검증 ----
import statsmodels.formula.api as smf
df["stay"] = df["M일HAP"].clip(upper=60)
st = pd.DataFrame({y: {"가중평균(일)": wm(df[df.year==y].stay.dropna(), df[df.year==y].loc[df[df.year==y].stay.notna(), W]),
                       "5일이하 비중(%)": wm((df[df.year==y].stay<=5).astype(int), df[df.year==y][W])*100}
                   for y in (2024,2025)}).T
print("\n[체재기간 추이]\n", st.round(2))
b = df.copy(); b["TYP"] = b.TYP.map({1:"개별",2:"에어텔",3:"단체"}); b["yr25"]=(b.year==2025).astype(int)
b["log_stay"] = np.log(b.stay.clip(lower=1))
DEMO = "C(nat_grp, Treatment('일본')) + first_visit + C(TYP, Treatment('개별')) + C(D_SEX) + C(D_AGE)"
d6 = b[b.cons_6==1].copy(); d6["fail"] = (d6.part_6==0).astype(int)
m2 = smf.logit(f"fail ~ {DEMO} + yr25 + log_stay", d6).fit(disp=0)
st.loc["기제검증","가중평균(일)"] = np.nan
st.round(2).to_csv(TAB/"tab2_2_4_stay.csv", encoding="utf-8-sig")
print(f"[기제] 체험 전환실패 log(체재) OR={np.exp(m2.params['log_stay']):.2f} (p={m2.pvalues['log_stay']:.3f}) — 체류가 길수록 실패 감소")
print(f"      단, 체재 통제 후에도 연도효과 유지(OR={np.exp(m2.params['yr25']):.2f}) → 체류 단축은 부분 기제")
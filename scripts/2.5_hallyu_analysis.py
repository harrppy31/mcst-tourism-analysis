# -*- coding: utf-8 -*-
"""2.5 한류: 경쟁 가설 검증 + 촉매 효과 (단계별 로짓, 조정확률)"""
from common import *
import statsmodels.formula.api as smf

df = load_all()
b = df.copy(); b["TYP"] = b.TYP.map({1:"개별",2:"에어텔",3:"단체"}); b["yr25"]=(b.year==2025).astype(int)
DEMO = "C(nat_grp, Treatment('일본')) + first_visit + C(TYP, Treatment('개별')) + C(D_SEX) + C(D_AGE) + yr25"

def run(dep, dat, extra=""):
    return smf.logit(f"{dep} ~ {DEMO}{extra}", dat).fit(disp=0)

# ---- 표 2-5-1: 단계별 로짓 OR ----
res = {}
for dep, dat in [("cons_any", b), ("conv", b[b.cons_any==1]), ("part_trad_any", b)]:
    res[(dep,"M2")] = run(dep, dat, " + h_motive")
    res[(dep,"M3")] = run(dep, dat, " + h_motive + trad_motive")
def orrow(mo, ts):
    o, p = np.exp(mo.params), mo.pvalues
    return {t: f"{o[t]:.2f}"+("***" if p[t]<.001 else "**" if p[t]<.01 else "*" if p[t]<.05 else "(ns)")
            for t in ts if t in o.index}
tab = pd.DataFrame({f"{d}-{m}": orrow(res[(d,m)], ["h_motive","trad_motive"])
                    for d in ["cons_any","conv","part_trad_any"] for m in ["M2","M3"]}).T
tab["McFadden"] = [round(res[(d,m)].prsquared,3) for d in ["cons_any","conv","part_trad_any"] for m in ["M2","M3"]]
tab.to_csv(TAB/"tab2_5_1_stepwise.csv", encoding="utf-8-sig")
print("[단계별 로짓 OR]\n", tab)
# 슬롯 편의 참고치 (방법론 노트용)
slot = run("cons_any", b, " + cons_8")
print(f"\n[참고] 슬롯 소비 변수(한류 고려) OR={np.exp(slot.params['cons_8']):.2f} → 기계적 음의 편의 확인")

# ---- 그림 2-5-1: 원시 vs 조정 비교 (묶은 막대 — 역전 시연) ----
raw = {h: wm(b.loc[b.h_motive==h, "part_trad_any"], b.loc[b.h_motive==h, W])*100 for h in (0,1)}
adj = {h: res[("part_trad_any","M3")].predict(b.assign(h_motive=h)).mean()*100 for h in (0,1)}
cmp = pd.DataFrame({"단순 비교(원시)": raw, "인구구성 통제(조정)": adj}).rename(index={0:"한류계기 無",1:"한류계기 有"})
ax = cmp.T.plot(kind="bar", figsize=(7,4.5), rot=0, color=["#95a5a6","#8e44ad"], width=.6)
for c in ax.containers: ax.bar_label(c, fmt="%.1f", fontsize=9)
ax.set_title("전통·역사 활동 참여율: 단순 비교의 착시와 통제 후 역전"); ax.set_ylabel("%")
caption(plt.gcf()); plt.tight_layout(rect=[0,.05,1,1])
plt.savefig(FIG/"fig2_5_1_reversal.png", dpi=150); plt.close()

# ---- 그림 2-5-2: 한류계기별 고려·전환·참여 조정확률 (묶은 막대) ----
ap = {}
for dep, dat, lab in [("cons_any",b,"전통 고려"),("conv",b[b.cons_any==1],"참여 전환"),("part_trad_any",b,"전통 참여")]:
    mo = res[(dep,"M3")]
    ap[lab] = {"한류계기 無": mo.predict(dat.assign(h_motive=0)).mean()*100,
               "한류계기 有": mo.predict(dat.assign(h_motive=1)).mean()*100}
ap = pd.DataFrame(ap)
ap.round(1).to_csv(TAB/"tab2_5_2_adjusted_prob.csv", encoding="utf-8-sig")
# 덤벨 차트: 두 집단 격차 비교의 실무 표준
fig, ax = plt.subplots(figsize=(7.5,3.8))
for i, out in enumerate(ap.columns):
    a0, a1 = ap.loc["한류계기 無", out], ap.loc["한류계기 有", out]
    ax.plot([a0, a1], [i, i], color="#bdc3c7", lw=3, zorder=1)
    ax.plot(a0, i, "o", color="#95a5a6", ms=11, zorder=2)
    ax.plot(a1, i, "o", color="#8e44ad", ms=11, zorder=2)
    ax.text(a0, i+.22, f"{a0:.1f}", ha="center", fontsize=9, color="#7f8c8d")
    ax.text(a1, i+.22, f"{a1:.1f}", ha="center", fontsize=9, color="#8e44ad", fontweight="bold")
    ax.text(max(a0,a1)+2.5, i, f"+{a1-a0:.1f}%p", va="center", fontsize=9, color="#8e44ad")
ax.set_yticks(range(len(ap.columns))); ax.set_yticklabels(ap.columns)
ax.set_ylim(-0.6, len(ap.columns)-0.3)
ax.set_xlabel("조정확률(%)"); ax.set_xlim(35, 95)
ax.plot([], [], "o", color="#95a5a6", label="한류계기 無")
ax.plot([], [], "o", color="#8e44ad", label="한류계기 有")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("한류 계기 유무별 조정확률 (인구구성 통제)")
ax.spines[["top","right"]].set_visible(False)
caption(fig); plt.tight_layout(rect=[0,.06,1,1])
plt.savefig(FIG/"fig2_5_2_adjusted.png", dpi=150); plt.close()
print("\n[조정확률(%)]\n", ap.round(1))
print("\n2.5 완료: fig2_5_1~2, tab2_5_1~2")

# ---- 표 2-5-3 & 그림 2-5-3: 활동 간 동시참여 연관분석 (lift) ----
# lift = P(B|A)/P(B). 1보다 크면 함께 소비되는 경향, 1보다 작으면 단절.
# 해석 주의: 한류-전통 lift<1은 인구구성 차이가 섞인 원시 연관이므로
# 반드시 위의 통제 분석(한류계기 OR>1)과 함께 제시할 것 (대체관계로 오독 금지).
g = df
def wp(mask): return g.loc[mask, W].sum() / g[W].sum()
pairs = [(5,6),(5,7),(6,7),(8,5),(8,6),(8,7)]
rows = []
for a, c in pairs:
    pA, pB = wp(g[f"part_{a}"]==1), wp(g[f"part_{c}"]==1)
    pAB = wp((g[f"part_{a}"]==1) & (g[f"part_{c}"]==1))
    rows.append({"쌍": f"{ACT[a]} × {ACT[c]}", "P(B)%": pB*100,
                 "P(B|A)%": pAB/pA*100, "lift": pAB/(pA*pB),
                 "구분": "전통 활동 간" if a != 8 else "한류 장소 × 전통"})
lf = pd.DataFrame(rows)
lf.round(2).to_csv(TAB/"tab2_5_3_lift.csv", encoding="utf-8-sig", index=False)
print("\n[활동 간 동시참여 lift]"); print(lf.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(8,4.6))
lfs = lf.sort_values("lift")
colors = ["#c0392b" if k=="전통 활동 간" else "#95a5a6" for k in lfs["구분"]]
ax.barh(lfs["쌍"], lfs["lift"], color=colors)
ax.axvline(1, color="k", lw=1, ls="--")
for i, v in enumerate(lfs["lift"]):
    ax.text(v+.04, i, f"{v:.2f}", va="center", fontsize=9)
ax.text(1.02, len(lfs)-.35, "lift=1 (독립)", fontsize=8, color="gray")
ax.set_xlabel("lift — 1보다 크면 동시 소비 경향")
ax.set_title("활동 간 동시참여: 전통끼리는 강하게 묶이고(적), 한류 장소와는 단절(회)")
ax.spines[["top","right"]].set_visible(False)
caption(fig); plt.tight_layout(rect=[0,.05,1,1])
plt.savefig(FIG/"fig2_5_3_lift.png", dpi=150); plt.close()
print("\n2.5 lift 소절 완료: fig2_5_3, tab2_5_3")
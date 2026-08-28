# -*- coding: utf-8 -*-
"""2.4 유형 구성 + 다항 로짓(누가 이탈하나) + 활동별 조준 모형"""
from common import *
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import MNLogit
import patsy

df = load_all()

# ---- 표 2-4-1 & 그림 2-4-1: 사람단위 5유형 구성비 (100% 누적 막대) ----
t = pd.DataFrame({y: df[df.year==y].groupby("cluster")[W].sum()/df[df.year==y][W].sum()*100
                  for y in (2024,2025)}).reindex(CORD)
t.round(1).to_csv(TAB/"tab2_4_1_cluster_share.csv", encoding="utf-8-sig")
print("[유형 구성비(%)]\n", t.round(1))
ax = t.T.plot(kind="bar", stacked=True, figsize=(6.5,5), rot=0,
              color=[CCOL[c] for c in CORD], width=.55)
for c in ax.containers: ax.bar_label(c, fmt="%.1f", fontsize=8, label_type="center")
ax.set_title("전통·역사 활동 퍼널 유형 구성비 (가중 %)"); ax.set_ylabel("%")
ax.legend(fontsize=8, bbox_to_anchor=(1.01,1))
caption(plt.gcf()); plt.tight_layout(rect=[0,.04,1,1])
plt.savefig(FIG/"fig2_4_1_cluster.png", dpi=150); plt.close()

# ---- 표 2-4-2: 다항 로짓 (기준 = 완전실행형) ----
m = df[["cluster","nat_grp","first_visit","TYP","D_SEX","D_AGE","year"]].dropna().copy()
m["TYP"] = m.TYP.map({1:"개별",2:"에어텔",3:"단체"})
m["yr25"] = (m.year==2025).astype(int)
m["cluster"] = pd.Categorical(m.cluster, categories=CORD)
y_, X_ = patsy.dmatrices(
    "cluster ~ C(nat_grp, Treatment('일본')) + first_visit + C(TYP, Treatment('개별')) + C(D_SEX) + C(D_AGE) + yr25",
    m, return_type="dataframe")
fit = MNLogit(y_, X_).fit(disp=0)
alts = CORD[1:]
rrr = pd.DataFrame(np.exp(fit.params.values), index=X_.columns, columns=alts)
pv  = pd.DataFrame(fit.pvalues.values, index=X_.columns, columns=alts)
out = rrr.round(2).astype(str)
for a in alts:
    out[a] += np.where(pv[a]<.001,"***",np.where(pv[a]<.01,"**",np.where(pv[a]<.05,"*","")))
out.to_csv(TAB/"tab2_4_2_mnlogit_rrr.csv", encoding="utf-8-sig")
print("\n[다항 로짓 RRR]\n", out)

# ---- 그림 2-4-2: 프로파일별 예측확률 (누적 막대) ----
def avg_pred(setcols):
    Xc = X_.copy()
    for k, v in setcols.items(): Xc[k] = v
    return fit.predict(Xc.values).mean(axis=0)
T_D, T_G = "C(TYP, Treatment('개별'))[T.에어텔]", "C(TYP, Treatment('개별'))[T.단체]"
profs = {"개별·첫방문": {"first_visit":1, T_D:0, T_G:0},
         "개별·재방문": {"first_visit":0, T_D:0, T_G:0},
         "단체·첫방문": {"first_visit":1, T_D:0, T_G:1}}
pp = pd.DataFrame({k: avg_pred(v) for k, v in profs.items()}, index=CORD).T*100
pp.round(1).to_csv(TAB/"tab2_4_3_pred_profiles.csv", encoding="utf-8-sig")
ax = pp[CORD].plot(kind="bar", stacked=True, figsize=(7,5), rot=0,
                   color=[CCOL[c] for c in CORD], width=.55)
for c in ax.containers: ax.bar_label(c, fmt="%.0f", fontsize=8, label_type="center")
ax.set_title("여행 프로파일별 유형 소속 예측확률 (%)"); ax.set_ylabel("%")
ax.legend(fontsize=8, bbox_to_anchor=(1.01,1))
caption(plt.gcf()); plt.tight_layout(rect=[0,.04,1,1])
plt.savefig(FIG/"fig2_4_2_profiles.png", dpi=150); plt.close()

# ---- 그림 2-4-3: 완전이탈형 주요 위험요인 (가로 막대) ----
# 포레스트 플롯: 오즈비·상대위험 제시의 실무 표준 (점 = RRR, 선 = 95% CI)
coef = pd.DataFrame(fit.params.values, index=X_.columns, columns=alts)
se   = pd.DataFrame(fit.bse.values,    index=X_.columns, columns=alts)
sel = {"중화권 (vs 일본)": ("C(nat_grp, Treatment('일본'))[T.중화권]", 1),
       "구미주 (vs 일본)": ("C(nat_grp, Treatment('일본'))[T.구미주]", 1),
       "재방문 (vs 첫방문)": ("first_visit", -1),          # 계수 부호 반전 = 역수
       "단체여행 (vs 개별)": (T_G, 1),
       "2025년 (vs 2024)": ("yr25", 1)}
rows = []
for lab, (k, sgn) in sel.items():
    b_, s_ = sgn*coef.loc[k,"완전이탈형"], se.loc[k,"완전이탈형"]
    rows.append({"lab":lab, "or":np.exp(b_), "lo":np.exp(b_-1.96*s_), "hi":np.exp(b_+1.96*s_)})
fp = pd.DataFrame(rows).sort_values("or")
fig, ax = plt.subplots(figsize=(7.5,4.2))
ax.axvline(1, color="gray", lw=1, ls="--")
for i, (_, r) in enumerate(fp.iterrows()):
    col = "#c0392b" if r["or"] > 1 else "#5dade2"
    ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=2)
    ax.plot(r["or"], i, "o", color=col, ms=8)
    ax.text(r["hi"]+.07, i, f'{r["or"]:.2f}배', va="center", fontsize=9)
ax.set_yticks(range(len(fp))); ax.set_yticklabels(fp["lab"])
ax.set_xlabel("상대위험비(RRR, 95% 신뢰구간) — 1보다 크면 완전이탈 위험 증가")
ax.set_title("완전이탈형이 될 상대위험 (기준: 완전실행형)")
ax.spines[["top","right"]].set_visible(False)
caption(fig); plt.tight_layout(rect=[0,.05,1,1])
plt.savefig(FIG/"fig2_4_3_risk.png", dpi=150); plt.close()

# ---- 표 2-4-4: 활동별 조준 모형 (체험 전환실패 / 고궁 고려 / 박물관 현지발견) ----
b = df.copy(); b["TYP"] = b.TYP.map({1:"개별",2:"에어텔",3:"단체"}); b["yr25"]=(b.year==2025).astype(int)
DEMO = "C(nat_grp, Treatment('일본')) + first_visit + C(TYP, Treatment('개별')) + C(D_SEX) + C(D_AGE) + yr25"
def orfit(dep, dat):
    mo = smf.logit(f"{dep} ~ {DEMO} + h_motive + trad_motive", dat).fit(disp=0)
    o, p = np.exp(mo.params), mo.pvalues
    return pd.Series({k: f"{o[k]:.2f}"+("***" if p[k]<.001 else "**" if p[k]<.01 else "*" if p[k]<.05 else "")
                      for k in o.index})
d6 = b[b.cons_6==1].copy(); d6["fail"] = (d6.part_6==0).astype(int)
t44 = pd.DataFrame({"체험: 고려자 전환실패": orfit("fail", d6),
                    "고궁: 고려 형성": orfit("cons_5", b),
                    "박물관: 현지발견 참여": orfit("part_7", b[b.cons_7==0])})
t44.to_csv(TAB/"tab2_4_4_activity_models.csv", encoding="utf-8-sig")
print("\n[활동별 조준 모형]\n", t44)
print("\n2.4 완료: fig2_4_1~3, tab2_4_1~4")
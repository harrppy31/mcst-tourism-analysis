# -*- coding: utf-8 -*-
"""2.4 누가 끊기는가: 병목별 이진 로짓 4개 (2.3의 2×2 칸에 대응) — 공통식 logit P(Y)=β0+β·[국적권, 방문이력, 여행형태, 성별, 연령대, 연도]
   tab2_4_1 OR 히트맵 표 / tab2_4_1b 모형별 n·사건수·AIC / tab2_4_2 조정확률 / tab2_4_3 국적권별 병목 인원
   fig2_4_1 히트맵 / fig2_4_2 국적권별 조정확률 / fig2_4_3 병목 인원
   (부록) APPENDIX=True: 3활동 통합 4상태 구성비·다항로짓"""
from common import *
from regtools import fit_logit, or_table, model_info, adj_prob, pretty

df = load_all()
APPENDIX = False

# ---- 병목 모형 4개 ----
d6 = df[df.cons_6==1].copy(); d6["fail6"] = (d6.part_6==0).astype(int)
MODELS = {  # 이름: (종속변수, 데이터, 뜻)
    "고궁: 고려 형성":        ("cons_5", df,               "고궁을 상위 고려에 넣을 확률"),
    "전통체험: 고려 형성":    ("cons_6", df,               "전통체험을 상위 고려에 넣을 확률"),
    "전통체험: 전환 실패":    ("fail6",  d6,               "계획했는데 못 할 확률 (고려자 중)"),
    "박물관: 비우선고려 참여": ("part_7", df[df.cons_7==0], "상위 고려에 없던 사람 중 참여할 확률"),
}
fits, ORs, Ps, info = {}, {}, {}, []
for name, (dep, dat, _) in MODELS.items():
    m = fit_logit(f"{dep} ~ {DEMO}", dat); t = or_table(m)
    fits[name] = (m, dat); ORs[name] = t.OR; Ps[name] = t.p; info.append({"모형": name, **model_info(m)})
OR, P = pd.DataFrame(ORs).drop("절편"), pd.DataFrame(Ps).drop("절편")
ROWS = ["국적: 중국", "국적: 대만·홍콩", "국적: 동남아", "국적: 미주", "국적: 유럽", "국적: 기타", "첫방문 (vs 재방문)",
        "여행형태: 에어텔", "여행형태: 단체", "성별: 여성", "연령: 15~19세", "연령: 20대", "연령: 30대", "연령: 40대", "연령: 50대", "2025년 (vs 2024)"]
ROWS = [r for r in ROWS if r in OR.index] + [r for r in OR.index if r not in ROWS]; OR, P = OR.loc[ROWS], P.loc[ROWS]
(OR.round(2).astype(str) + P.apply(lambda c: c.map(star))).to_csv(TAB/"tab2_4_1_bottleneck_or.csv", encoding="utf-8-sig")
pd.DataFrame(info).to_csv(TAB/"tab2_4_1b_model_info.csv", index=False, encoding="utf-8-sig")
print("[병목 로짓 OR]\n", OR.round(2).astype(str) + P.apply(lambda c: c.map(star))); print("\n[모형 정보]\n", pd.DataFrame(info).to_string(index=False))

fig, ax = plt.subplots(figsize=(8.5, .38*len(OR)+1.6))
logor = np.log(OR.values); mask = P.values >= .05
ax.imshow(np.where(mask, np.nan, logor), cmap="RdBu_r", vmin=-1.2, vmax=1.2, aspect="auto")
for i in range(OR.shape[0]):
    for j in range(OR.shape[1]):
        ax.text(j, i, f"{OR.iat[i,j]:.2f}{star(P.iat[i,j])}", ha="center", va="center", fontsize=8,
                color="white" if (not mask[i,j] and abs(logor[i,j])>.7) else ("#7f8c8d" if mask[i,j] else "black"))
ax.set_xticks(range(OR.shape[1])); ax.set_xticklabels(OR.columns, fontsize=9); ax.set_yticks(range(OR.shape[0])); ax.set_yticklabels(OR.index, fontsize=8.5)
ax.set_title("활동별 병목 모형 오즈비 — 색은 p<.05인 칸만 (빨강 ↑, 파랑 ↓)  기준: 일본·재방문·개별·남성·60대 이상·2024", fontsize=9.5); ax.tick_params(length=0)
savefig("fig2_4_1_bottleneck_heatmap")

# ---- 조정확률: 공변량 분포는 그대로, 한 변수만 바꿔 예측한 가중평균 ----
rows = []
for name, (m, dat) in fits.items():
    for k in NATS: rows.append({"모형": name, "구분": "국적권", "범주": k, "조정확률%": adj_prob(m, dat, "nat_grp", k)})
    for code, lab in AGE_LAB.items(): rows.append({"모형": name, "구분": "연령대", "범주": lab, "조정확률%": adj_prob(m, dat, "D_AGE", code)})
    for k in ["개별", "에어텔", "단체"]: rows.append({"모형": name, "구분": "여행형태", "범주": k, "조정확률%": adj_prob(m, dat, "TYPl", k)})
    for v, lab in [(1, "첫방문"), (0, "재방문")]: rows.append({"모형": name, "구분": "방문이력", "범주": lab, "조정확률%": adj_prob(m, dat, "first_visit", v)})
ap = pd.DataFrame(rows).round(1)
apt = ap.pivot_table(index=["구분","범주"], columns="모형", values="조정확률%", sort=False).round(1)
apt.to_csv(TAB/"tab2_4_2_adjusted_prob.csv", encoding="utf-8-sig"); print("\n[조정확률(%)]\n", apt)
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
for ax, name in zip(axes, ["고궁: 고려 형성", "전통체험: 전환 실패", "박물관: 비우선고려 참여"]):
    s = ap[(ap.모형==name)&(ap.구분=="국적권")].set_index("범주").loc[NATS, "조정확률%"]; base = s["일본"]
    ax.axvline(base, color="gray", lw=1, ls="--")
    for i, (k, v) in enumerate(s.items()):
        bad = (v > base) if name == "전통체험: 전환 실패" else (v < base)
        col = "#c0392b" if bad else "#5dade2"
        ax.hlines(i, base, v, color=col, lw=2); ax.plot(v, i, "o", color=col, ms=8)
        ax.text(v + (0.6 if v>=base else -0.6), i, f"{v:.0f}%", va="center", ha="left" if v>=base else "right", fontsize=8.5)
    ax.set_xlim(s.min()*0.75, s.max()*1.18); ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index, fontsize=9)
    ax.set_title(name, fontsize=10.5); ax.set_xlabel(MODELS[name][2], fontsize=8.5); ax.spines[["top","right"]].set_visible(False)
plt.suptitle("국적권별 조정 예측확률 — 국적 외 특성의 분포를 동일하게 표준화 (빨강은 나쁜 쪽, 점선은 일본)")
savefig("fig2_4_2_adjusted_by_nat", rect=(0,.05,1,.93))

# ---- 비율 × 규모: 병목에 걸린 인원 (2025) ----
g25 = df[df.year==2025]; rows = []
for k in NATS:
    d = g25[g25.nat_grp==k]; c6 = d[d.cons_6==1]
    rows.append({"국적권": k, "방한객(만)": d[W].sum()/1e4,
                 "고궁 비우선고려 미참여 %": wm((d.cons_5==0)&(d.part_5==0), d[W])*100, "고궁 비우선고려 미참여 (만)": d.loc[(d.cons_5==0)&(d.part_5==0), W].sum()/1e4,
                 "전통체험 고려자(만)": c6[W].sum()/1e4, "전통체험 계획미실행 %": wm(c6.part_6==0, c6[W])*100 if len(c6) else np.nan,
                 "전통체험 계획미실행 (만)": c6.loc[c6.part_6==0, W].sum()/1e4, "전통 전혀 미참여 (만)": d.loc[d.part_trad_any==0, W].sum()/1e4})
sz = pd.DataFrame(rows).set_index("국적권").round(1); sz.to_csv(TAB/"tab2_4_3_bottleneck_size_by_nat.csv", encoding="utf-8-sig")
print("\n[병목별 국적권 인원(만, 2025)]\n", sz)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
for ax, col_n, col_p, ttl in zip(axes, ["고궁 비우선고려 미참여 (만)", "전통체험 계획미실행 (만)"], ["고궁 비우선고려 미참여 %", "전통체험 계획미실행 %"],
                                  ["고궁: 상위 고려에도 없고 가지도 않은 사람", "전통체험: 계획했지만 못 한 사람"]):
    o = sz.sort_values(col_n); ax.barh(o.index, o[col_n], color=["#c0392b" if i in ("중국","일본") else "#95a5a6" for i in o.index])
    for i, (n_, p_) in enumerate(zip(o[col_n], o[col_p])): ax.text(n_ + o[col_n].max()*.02, i, f"{n_:.0f}만  ({p_:.0f}%)", va="center", fontsize=8.5)
    ax.set_xlim(0, o[col_n].max()*1.35); ax.set_title(ttl, fontsize=10.5); ax.set_xlabel("만 명 (괄호는 해당 국적권 내 비율)"); ax.spines[["top","right"]].set_visible(False)
plt.suptitle("병목에 걸린 사람 수 (2025, 가중): 계획 병목은 중국·일본에 몰려 있고, 실행 병목은 흩어져 있다")
savefig("fig2_4_3_bottleneck_size", rect=(0,.05,1,.92))

if APPENDIX:   # 3활동 통합 4상태 (부록)
    from statsmodels.discrete.discrete_model import MNLogit; import patsy
    t = pd.DataFrame({y: df[df.year==y].groupby("type4")[W].sum()/df[df.year==y][W].sum()*100 for y in (2024, 2025)}).reindex(TYPE4).round(1)
    t.to_csv(TAB/"tabA_type4_share.csv", encoding="utf-8-sig"); print("\n[부록 통합 4상태 구성비]\n", t)
    m = df[["type4","nat_grp","first_visit","TYPl","D_SEX","D_AGE","yr25"]].dropna().copy(); m["type4"] = pd.Categorical(m.type4, categories=TYPE4)
    y_, X_ = patsy.dmatrices(f"type4 ~ {DEMO}", m, return_type="dataframe"); fit = MNLogit(y_, X_).fit(disp=0)
    rrr = pd.DataFrame(np.exp(fit.params.values), index=[pretty(k) for k in X_.columns], columns=TYPE4[1:])
    pv = pd.DataFrame(fit.pvalues.values, index=rrr.index, columns=TYPE4[1:])
    (rrr.round(2).astype(str) + pv.apply(lambda c: c.map(star))).to_csv(TAB/"tabA_mnlogit_rrr.csv", encoding="utf-8-sig")
print("\n2.4 완료: fig2_4_1~3, tab2_4_1~3")

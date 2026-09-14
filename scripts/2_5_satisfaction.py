# -*- coding: utf-8 -*-
"""2.5 참여 뒤의 경험은 나빠졌는가 — 본 분석: 활동별 만족도(문12, 매우 만족=5 vs 그 외) / 보조: 대표경험(문8-1 상위 3개)
   ※ 4·5점=만족으로 자르면 사건이 4%뿐이라 5점 기준 사용. 참여자 한정, DEMO 통제.
   tab2_5_1 만족도 5점 비율(연도별) / tab2_5_2 만족도 로짓 OR / tab2_5_3 연도효과 단계별 비교(참여 이전 4 + 만족 3 + 대표경험 3)
   tab2_5_4 대표경험 로짓 OR(보조) / fig2_5_1 연도효과 포레스트"""
from common import *
from regtools import fit_logit, or_table, model_info

df = load_all()

# ---- 표 2-5-1: 참여자 중 '매우 만족' 비율 ----
t1 = pd.DataFrame({y: {NAME[c]: wm(df[(df.year==y)&(df[f"part_{c}"]==1)&df[f"sat5_{c}"].notna()][f"sat5_{c}"],
                                    df[(df.year==y)&(df[f"part_{c}"]==1)&df[f"sat5_{c}"].notna()][W])*100 for c in TRAD} for y in (2024, 2025)})
t1["변화(%p)"] = t1[2025]-t1[2024]; t1.round(1).to_csv(TAB/"tab2_5_1_sat5_rate.csv", encoding="utf-8-sig")
print("[참여자 중 매우 만족(5점) 비율 %]\n", t1.round(1))

# ---- 표 2-5-2·2-5-4: 만족도 로짓(본) / 대표경험 로짓(보조), 참여자 한정 ----
fits_sat, fits_sig, cols_sat, cols_sig, info = {}, {}, {}, {}, []
for c in TRAD:
    d = df[(df[f"part_{c}"]==1)].copy()
    ds = d[d[f"sat5_{c}"].notna()].copy(); ds["y"] = ds[f"sat5_{c}"].astype(int)
    m = fit_logit(f"y ~ {DEMO}", ds); fits_sat[c] = (m, ds); cols_sat[NAME[c]] = or_table(m)["표기"]; info.append({"모형": f"{NAME[c]} 만족", **model_info(m)})
    m2 = fit_logit(f"sig3_{c} ~ {DEMO}", d); fits_sig[c] = (m2, d); cols_sig[NAME[c]] = or_table(m2)["표기"]; info.append({"모형": f"{NAME[c]} 대표경험", **model_info(m2)})
pd.DataFrame(cols_sat).drop("절편").to_csv(TAB/"tab2_5_2_satisfaction_or.csv", encoding="utf-8-sig")
pd.DataFrame(cols_sig).drop("절편").to_csv(TAB/"tab2_5_4_representative_or.csv", encoding="utf-8-sig")
pd.DataFrame(info).to_csv(TAB/"tab2_5_2b_model_info.csv", index=False, encoding="utf-8-sig")
print("\n[만족도(5점) 로짓 OR]\n", pd.DataFrame(cols_sat).drop("절편")); print("\n[모형 정보]\n", pd.DataFrame(info).to_string(index=False))

# ---- 표 2-5-3 & 그림 2-5-1: 연도 효과, 단계별 ----
d6 = df[df.cons_6==1].copy(); d6["fail6"] = (d6.part_6==0).astype(int)
stage = {"고궁: 고려 형성 (2.4)": fit_logit(f"cons_5 ~ {DEMO}", df), "전통체험: 고려 형성 (2.4)": fit_logit(f"cons_6 ~ {DEMO}", df),
         "전통체험: 전환 실패 (2.4)": fit_logit(f"fail6 ~ {DEMO}", d6), "박물관: 비우선고려 참여 (2.4)": fit_logit(f"part_7 ~ {DEMO}", df[df.cons_7==0])}
for c in TRAD: stage[f"{NAME[c]}: 만족도 5점 (2.5)"] = fits_sat[c][0]
for c in TRAD: stage[f"{NAME[c]}: 대표경험 (2.5 보조)"] = fits_sig[c][0]
rows = []
for lab, m in stage.items():
    t = or_table(m).loc["2025년 (vs 2024)"]
    rows.append({"모형": lab, "단계": "참여 이전" if "2.4" in lab else ("만족도" if "만족" in lab else "대표경험"), "OR": t.OR, "lo": t.lo, "hi": t.hi, "p": t.p})
t3 = pd.DataFrame(rows).round(3); t3.to_csv(TAB/"tab2_5_3_year_effect_by_stage.csv", index=False, encoding="utf-8-sig")
print("\n[2025년 효과 단계별]\n", t3)
fig, ax = plt.subplots(figsize=(8.5, 5.2)); ax.axvline(1, color="gray", lw=1, ls="--")
for i, r in enumerate(t3.itertuples()):
    sig = r.p < .05; col = ("#c0392b" if r.OR > 1 else "#2980b9") if sig else "#bdc3c7"
    ax.plot([r.lo, r.hi], [i, i], color=col, lw=2); ax.plot(r.OR, i, "o", color=col, ms=8)
    ax.text(r.hi*1.03, i, f"{r.OR:.2f}{star(r.p) or ' (ns)'}", va="center", fontsize=8.5)
for yline in (3.5, 6.5): ax.axhline(yline, color="k", lw=.6, ls=":")
ax.set_yticks(range(len(t3))); ax.set_yticklabels(t3.모형, fontsize=8.5); ax.invert_yaxis()
ax.set_xlabel("2025년 오즈비 (vs 2024, 인구구성 통제) — 회색은 유의하지 않음")
ax.set_title("2025년 변화는 참여 이전 단계에서만 나타나고, 참여 뒤 만족도·대표경험에는 없다")
ax.spines[["top","right"]].set_visible(False); savefig("fig2_5_1_year_effect_by_stage", rect=(0,.05,1,1))
print("\n2.5 완료: fig2_5_1, tab2_5_1~4")

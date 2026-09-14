# -*- coding: utf-8 -*-
"""3.1.1 사람 점수 P_v(i): 한류 계기 관광객이 활동 v(고궁·전통체험·박물관)에 참여할 예측확률
   표본: 한류 계기 관광객(h_motive=1). 2024 학습 → 2025 hold-out 검증.
   Model 0 인구변수(국적·성별·연령·방문이력·여행형태) / Model 1 +체류일수 [서비스용] / Model 2 +전통 계기 [진단용]
   tab3_1_1 활동별 Model 1 성능(AUC·Brier·calibration slope/intercept) / tab3_1_1b 모형 비교(AUC)
   tab3_1_2 최종 계수 / tab3_1_3 국적권×체류일 예측확률 / fig3_1_1 calibration·ROC / 3_1_model.pkl"""
from common import *
from regtools import fit_logit, or_table, model_info
import patsy, pickle
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
import statsmodels.api as sm

df = load_all(); df["part_any"] = df.part_trad_any
d = df[(df.h_motive == 1) & df.stay.notna() & df.nat_grp.notna()].copy(); tr, te = d[d.year == 2024], d[d.year == 2025]
BASE = "C(nat_grp, Treatment('일본')) + first_visit + C(TYPl, Treatment('개별')) + C(D_SEX, Treatment(1)) + C(D_AGE, Treatment(6))"
SPECS = {"Model 0 (인구변수)": BASE, "Model 1 (+체류일수) [서비스용]": f"log_stay_c + {BASE}", "Model 2 (+전통 계기) [진단용]": f"trad_motive + log_stay_c + {BASE}"}
DEPS = {"고궁·역사유적지": "part_5", "전통문화체험": "part_6", "박물관·전시관": "part_7", "전통 활동 전체": "part_any"}
print(f"한류 계기 관광객 {len(d):,}명 — 학습 {len(tr):,}(2024) / 검증 {len(te):,}(2025)")

def calib(y, p):
    """calibration slope·intercept: logit(y) ~ a + b·logit(p). 이상적 b=1, a=0"""
    lp = np.log(np.clip(p, 1e-6, 1-1e-6) / (1 - np.clip(p, 1e-6, 1-1e-6)))
    b = np.asarray(sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params); return float(b[1]), float(b[0])

# ---- 표 3-1-1 / 3-1-1b: 검증 ----
rows, auc_rows, preds = [], [], {}
for dep_lab, dep in DEPS.items():
    for name, rhs in SPECS.items():
        m = fit_logit(f"{dep} ~ {rhs}", tr); y, p = te[dep].values, m.predict(te).values
        preds[(dep_lab, name)] = p; auc_rows.append({"참여 예측 대상": dep_lab, "모형": name, "AUC": roc_auc_score(y, p)})
        if name.startswith("Model 1"):
            slope, icpt = calib(y, p)
            rows.append({"참여 예측 대상": dep_lab, "AUC(2025)": roc_auc_score(y, p), "Brier": brier_score_loss(y, p),
                         "calibration slope": slope, "calibration intercept": icpt,
                         "학습 n": len(tr), "검증 n": len(te), "검증 사건수": int(y.sum()), "검증 참여율%": y.mean()*100})
t1 = pd.DataFrame(rows).round(3); t1.to_csv(TAB/"tab3_1_1_performance.csv", index=False, encoding="utf-8-sig")
t1b = pd.DataFrame(auc_rows).pivot(index="참여 예측 대상", columns="모형", values="AUC").round(3)[list(SPECS)]
t1b.to_csv(TAB/"tab3_1_1b_model_compare.csv", encoding="utf-8-sig")
print("\n[표 3-1-1] 서비스용 Model 1 성능\n", t1.to_string(index=False))
print("\n[표 3-1-1b] 모형별 AUC — 전통 계기를 넣어도 개선폭이 작아 서비스 모형에서 제외\n", t1b.to_string())

# ---- 최종 모형(두 해 전체 적합) ----
SVC = SPECS["Model 1 (+체류일수) [서비스용]"]; finals, coef = {}, {}
for dep_lab, dep in DEPS.items():
    m = fit_logit(f"{dep} ~ {SVC}", d); finals[dep_lab] = m; coef[dep_lab] = or_table(m).drop("절편")["표기"]
    i = model_info(m); print(f"  최종 {dep_lab}: n={i['n']}, 사건 {i['사건수']}, pseudo-R² {i['pseudo_R2']}")
pd.DataFrame(coef).to_csv(TAB/"tab3_1_2_final_coef.csv", encoding="utf-8-sig")
print("\n[최종 계수 OR]\n", pd.DataFrame(coef).to_string())

# ---- 표 3-1-2: 국적권 × 체류일 예측확률 ----
mu = wm(df.loc[df.log_stay.notna(), "log_stay"], df.loc[df.log_stay.notna(), W]); rows = []
for lab, m in finals.items():
    for k in NATS:
        for days in (3, 5, 7, 10):
            X = d.assign(nat_grp=k, log_stay_c=np.log(days) - mu)
            rows.append({"활동": lab, "국적권": k, "체류일": days, "예측확률%": np.average(m.predict(X), weights=X[W])*100})
t3 = pd.DataFrame(rows).pivot_table(index=["국적권","체류일"], columns="활동", values="예측확률%").round(1)[list(DEPS)]
t3.to_csv(TAB/"tab3_1_3_lookup.csv", encoding="utf-8-sig"); print("\n[국적권×체류일 활동별 예측확률(%)]\n", t3.to_string())

# ---- 저장 (patsy design_info는 pickle 불가 → 참조 프레임 저장) ----
ref = d[["nat_grp","first_visit","TYPl","D_SEX","D_AGE","log_stay_c"]].drop_duplicates().reset_index(drop=True)
with open(TAB/"3_1_model.pkl", "wb") as f:
    pickle.dump({"formula": SVC, "log_stay_mean": mu, "ref_frame": ref, "models": {k: {"params": m.params} for k, m in finals.items()}}, f)

# ---- 그림 ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
COL = {"고궁·역사유적지":"#c0392b", "전통문화체험":"#e67e22", "박물관·전시관":"#2980b9"}
axes[0].plot([0,1],[0,1], "--", color="gray", lw=1)
for lab, c in COL.items():
    y, p = te[DEPS[lab]].values, preds[(lab, "Model 1 (+체류일수) [서비스용]")]
    cal = pd.DataFrame({"p":p, "y":y, "b":pd.qcut(p, 10, labels=False, duplicates="drop")}).groupby("b").agg(pred=("p","mean"), obs=("y","mean"))
    axes[0].plot(cal.pred, cal.obs, "o-", color=c, ms=5, label=lab)
    fpr, tpr, _ = roc_curve(y, p); axes[1].plot(fpr, tpr, color=c, lw=2, label=f"{lab}  AUC={roc_auc_score(y,p):.3f}")
axes[0].set_xlabel("예측 확률 (10분위 평균)"); axes[0].set_ylabel("실제 참여율"); axes[0].set_title("Calibration (2025 hold-out)"); axes[0].legend(fontsize=8, frameon=False)
axes[1].plot([0,1],[0,1], "--", color="gray", lw=1); axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR"); axes[1].set_title("ROC (2025 hold-out)"); axes[1].legend(fontsize=8, frameon=False)
for ax in axes: ax.spines[["top","right"]].set_visible(False)
savefig("fig3_1_1_calibration_roc", rect=(0,.05,1,1)); print("\n3.1 완료: tab3_1_1~3, fig3_1_1, 3_1_model.pkl")
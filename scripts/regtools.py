# -*- coding: utf-8 -*-
"""회귀 공용 함수. 모든 로짓은 여기 fit_logit()으로 돌린다.
   - fit_logit(formula, data, weighted=False): 비가중 Logit(본 분석) / 정규화 가중 Binomial GLM + HC1(강건성)
   - or_table(fit): 항별 OR·95%CI·p·별표 + 한글 라벨
   - adj_prob(fit, data, col, val): 조정 예측확률 — 공변량 분포 그대로 두고 col만 val로 바꿔 예측한 가중평균
   - gvif(formula, data): 항별 GVIF, GVIF^(1/2df)
   - sparse_cells(data, y, cols): 범주별 raw n / 사건 / 비사건
   - model_info(fit): n, 사건수, 가중 모집단, AIC, pseudo-R², 수렴 여부"""
import numpy as np, pandas as pd, patsy
import statsmodels.api as sm, statsmodels.formula.api as smf
from common import W, AGE_LAB, AGE_BASE, star

def fit_logit(formula, data, weighted=False):
    d = data.copy()
    if weighted:
        d["_w"] = d[W] / d[W].mean()                       # 평균 1로 정규화 → p값 부풀림 방지
        m = smf.glm(formula, d, family=sm.families.Binomial(), freq_weights=d["_w"]).fit(cov_type="HC1")
        m._weighted = True
    else:
        m = smf.logit(formula, d).fit(disp=0, maxiter=200)
        m._weighted = False
    m._data = d; m._formula = formula
    return m

def pretty(k):
    k = (k.replace("C(nat_grp, Treatment('일본'))[T.", "국적: ").replace("C(TYPl, Treatment('개별'))[T.", "여행형태: ")
          .replace("C(D_SEX, Treatment(1))[T.2", "성별: 여성").replace(f"C(D_AGE, Treatment({AGE_BASE}))[T.", "연령: ").replace("]", ""))
    if k.startswith("연령: "):
        try: k = "연령: " + AGE_LAB[int(float(k[4:]))]
        except (ValueError, KeyError): pass
    return {"first_visit":"첫방문 (vs 재방문)", "yr25":"2025년 (vs 2024)", "Intercept":"절편",
            "h_motive":"한류 계기", "trad_motive":"전통 계기", "part_8":"한류 장소방문",
            "log_stay_c":"log(체류일수), 중심화", "h_motive:log_stay_c":"한류 계기 × log(체류)"}.get(k, k)

def or_table(m):
    ci = np.exp(m.conf_int())
    t = pd.DataFrame({"OR": np.exp(m.params), "lo": ci[0], "hi": ci[1], "p": m.pvalues})
    t["표기"] = t.OR.round(2).astype(str) + t.p.map(star)
    t.index = [pretty(k) for k in t.index]
    return t

def model_info(m):
    d, y = m._data, m.model.endog
    return {"n": int(m.nobs), "사건수": int(np.round(y.sum())), "가중 모집단(만)": round(d[W].sum()/1e4, 1),
            "AIC": round(float(m.aic), 1), "pseudo_R2": round(float(getattr(m, "prsquared", np.nan)), 3),
            "수렴": bool(getattr(m, "mle_retvals", {}).get("converged", True)), "가중": m._weighted}

def adj_prob(m, data, col, val, weights=W):
    """공변량 분포는 그대로 두고 col을 val로 바꿔 예측한 확률의 (가중)평균 → %"""
    pred = m.predict(data.assign(**{col: val}))
    return float(np.average(pred, weights=data[weights])) * 100

def gvif(formula, data):
    """Fox & Monette GVIF. 항별로 묶어 계산. GVIF^(1/2df) > 2 면 의심."""
    rhs = formula.split("~", 1)[1] if "~" in formula else formula
    X = patsy.dmatrix(rhs, data, return_type="dataframe").drop(columns="Intercept", errors="ignore")
    corr = np.corrcoef(X.values.T); cols = list(X.columns)
    terms = {}
    for i, c in enumerate(cols): terms.setdefault(c.split("[")[0], []).append(i)
    rows = []
    for t, idx in terms.items():
        rest = [i for i in range(len(cols)) if i not in idx]
        g = (np.linalg.det(corr[np.ix_(idx, idx)]) * np.linalg.det(corr[np.ix_(rest, rest)]) / np.linalg.det(corr))
        rows.append({"항": _term_label(t), "df": len(idx), "GVIF": round(g, 3), "GVIF^(1/2df)": round(g ** (1 / (2 * len(idx))), 3)})
    return pd.DataFrame(rows)

def _term_label(t):
    return {"C(nat_grp, Treatment('일본'))":"국적권", "C(TYPl, Treatment('개별'))":"여행형태", "C(D_SEX, Treatment(1))":"성별",
            f"C(D_AGE, Treatment({AGE_BASE}))":"연령대", "first_visit":"방문이력", "yr25":"연도", "h_motive":"한류 계기",
            "trad_motive":"전통 계기", "part_8":"한류 장소방문", "log_stay_c":"log(체류)", "h_motive:log_stay_c":"한류×log(체류)"}.get(t, t)

def sparse_cells(data, y, cols=("nat_grp", "TYPl", "D_SEX", "D_AGE", "first_visit", "yr25")):
    """범주별 raw n / 사건 / 비사건 — 희소 셀·분리(separation) 점검"""
    rows = []
    for c in cols:
        for k, g in data.groupby(c):
            e = int(g[y].sum()); rows.append({"변수": _term_label({"nat_grp":"C(nat_grp, Treatment('일본'))", "TYPl":"C(TYPl, Treatment('개별'))",
                                                                 "D_SEX":"C(D_SEX, Treatment(1))", "D_AGE":f"C(D_AGE, Treatment({AGE_BASE}))",
                                                                 "first_visit":"first_visit", "yr25":"yr25"}.get(c, c)),
                                              "범주": AGE_LAB.get(k, k) if c == "D_AGE" else k, "raw_n": len(g), "사건": e, "비사건": len(g) - e,
                                              "사건율%": round(e / len(g) * 100, 1)})
    return pd.DataFrame(rows)

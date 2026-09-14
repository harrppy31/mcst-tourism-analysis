# -*- coding: utf-8 -*-
"""부록 진단: 2.4 병목 모형 4 + 2.5 만족도 3 + 2.6 핵심 2 = 9개 로짓에 대해
   tabA_gvif        항별 GVIF (모형별)            tabA_sparse   범주별 raw n·사건·비사건 (희소셀·분리 점검)
   tabA_weighted    비가중 Logit vs 정규화 가중 GLM(HC1) OR 비교 (방향·유의성·크기)
   tabA_converged   수렴 여부·n·사건수·AIC          tabA_spline   log(체류) 선형 vs 스플라인(bs df=3) AIC 비교"""
from common import *
from regtools import fit_logit, or_table, model_info, gvif, sparse_cells

df = load_all(); df["part_any"] = df.part_trad_any
d6 = df[df.cons_6==1].copy(); d6["fail6"] = (d6.part_6==0).astype(int)
sub = df[df.stay.notna()].copy(); tgt = df[(df.h_motive==1) & df.stay.notna()].copy()
MODELS = {"2.4 고궁 고려": (f"cons_5 ~ {DEMO}", df), "2.4 전통체험 고려": (f"cons_6 ~ {DEMO}", df),
          "2.4 전통체험 전환실패": (f"fail6 ~ {DEMO}", d6), "2.4 박물관 비우선참여": (f"part_7 ~ {DEMO}", df[df.cons_7==0])}
for c in TRAD:
    ds = df[(df[f"part_{c}"]==1) & df[f"sat5_{c}"].notna()].copy(); ds["y"] = ds[f"sat5_{c}"].astype(int); MODELS[f"2.5 {NAME[c]} 만족5점"] = (f"y ~ {DEMO}", ds)
MODELS["2.6 전체: 한류계기+전통계기→참여"] = (f"part_any ~ h_motive + trad_motive + {DEMO}", sub); MODELS["2.6 타깃: 전통계기+log체류→참여"] = (f"part_any ~ trad_motive + log_stay_c + {DEMO}", tgt); MODELS["3.1 타깃: 서비스용(log체류)"] = (f"part_any ~ log_stay_c + {DEMO}", tgt)

gv, sp, cmp, conv = [], [], [], []
for name, (f, dat) in MODELS.items():
    g = gvif(f, dat); g.insert(0, "모형", name); gv.append(g)
    mu, mw = fit_logit(f, dat), fit_logit(f, dat, weighted=True); tu, tw = or_table(mu), or_table(mw)
    for k in tu.index:
        if k == "절편": continue
        cmp.append({"모형": name, "항": k, "비가중 OR": round(tu.loc[k,"OR"],3), "비가중 p": round(tu.loc[k,"p"],3), "가중 OR": round(tw.loc[k,"OR"],3), "가중 p": round(tw.loc[k,"p"],3),
                    "방향 일치": (tu.loc[k,"OR"]>1)==(tw.loc[k,"OR"]>1), "유의성 일치": (tu.loc[k,"p"]<.05)==(tw.loc[k,"p"]<.05)})
    conv.append({"모형": name, **model_info(mu)})
    y = f.split("~")[0].strip(); s = sparse_cells(dat, y); s.insert(0, "모형", name); sp.append(s)
pd.concat(gv).to_csv(TAB/"tabA_gvif.csv", index=False, encoding="utf-8-sig"); pd.concat(sp).to_csv(TAB/"tabA_sparse.csv", index=False, encoding="utf-8-sig")
C = pd.DataFrame(cmp); C.to_csv(TAB/"tabA_weighted_vs_unweighted.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(conv).to_csv(TAB/"tabA_converged.csv", index=False, encoding="utf-8-sig")
G = pd.concat(gv); print("[GVIF 최대값 (모형별)]\n", G.groupby("모형")["GVIF^(1/2df)"].max().round(2).to_string())
print("\n[가중 vs 비가중 일치율]\n", C.groupby("모형")[["방향 일치","유의성 일치"]].mean().round(2).to_string())
S = pd.concat(sp); print("\n[희소셀: 사건 또는 비사건 < 10]\n", S[(S.사건<10)|(S.비사건<10)].to_string(index=False) if ((S.사건<10)|(S.비사건<10)).any() else "없음")
print("\n[수렴·n]\n", pd.DataFrame(conv).to_string(index=False))

# log(체류) 함수형: 선형 vs 스플라인
m_lin = fit_logit(f"part_any ~ trad_motive + log_stay_c + {DEMO}", tgt); m_bs = fit_logit(f"part_any ~ trad_motive + bs(log_stay_c, df=3) + {DEMO}", tgt)
spl = pd.DataFrame([{"모형": "타깃: log(체류) 선형", "AIC": round(m_lin.aic,1), "df": int(m_lin.df_model)}, {"모형": "타깃: bs(log체류, df=3)", "AIC": round(m_bs.aic,1), "df": int(m_bs.df_model)}])
spl["ΔAIC(스플라인−선형)"] = [np.nan, round(m_bs.aic - m_lin.aic, 1)]; spl.to_csv(TAB/"tabA_spline.csv", index=False, encoding="utf-8-sig")
print("\n[체류 함수형 비교]\n", spl.to_string(index=False)); print("\n부록 진단 완료: tabA_gvif, tabA_sparse, tabA_weighted_vs_unweighted, tabA_converged, tabA_spline")
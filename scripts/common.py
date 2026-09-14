# -*- coding: utf-8 -*-
"""공용: 데이터 로드, 파생변수, 헬퍼. 모든 2_x·3_x 스크립트가 import.
   국적 매핑은 country_mapping.py, 회귀 함수는 regtools.py 에 있다."""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except ImportError:
    pass
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from country_mapping import survey_group, NATS
import logging; logging.getLogger("matplotlib.mathtext").setLevel(logging.ERROR)
plt.rcParams["axes.formatter.use_mathtext"] = False

plt.rcParams["font.family"] = "Malgun Gothic"   # 팀 전원 Windows 기준 단일 고정
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "외래관광객조사"
FIG  = ROOT / "outputs" / "figures"
TAB  = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

W = "weight"
ACT = {1:"식도락",2:"쇼핑",3:"자연경관",4:"휴양/휴식",5:"고궁/역사유적지",
       6:"전통문화체험",7:"박물관/전시관",8:"한류 장소 방문",9:"공연 관람",
       10:"지역축제",11:"유흥",12:"오락",13:"뷰티/미용",14:"치료/건강검진",
       15:"스포츠 관람",16:"스포츠 참가"}
KEY  = [5, 6, 7, 8]          # 고궁, 체험, 박물관, 한류
TRAD = [5, 6, 7]             # 전통·역사 3활동 (2.3~2.4 진단에서만 분리, 이후는 part_trad_any로 통합)
NAME = {5:"고궁·역사유적지", 6:"전통문화체험", 7:"박물관·전시관"}
AGE_BASE = 6                                                     # 회귀 기준범주: 60대 이상
AGE_LAB  = {1:"15~19세", 2:"20대", 3:"30대", 4:"40대", 5:"50대", 6:"60대 이상"}
CAP = "모집단: 외래관광객조사 여가·위락 및 지인방문 목적 응답자(가중치 적용) · 분석 기간: 2024–2025"

# 회귀 공용 통제변수 — 기준: 국적 일본 · 재방문 · 개별여행 · 남성 · 60대 이상 · 2024년
DEMO = (f"C(nat_grp, Treatment('일본')) + first_visit + C(TYPl, Treatment('개별'))"
        f" + C(D_SEX, Treatment(1)) + C(D_AGE, Treatment({AGE_BASE})) + yr25")

def wm(s, w): return np.average(s, weights=w)
def star(p):  return "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
def caption(fig): fig.text(0.01, 0.01, CAP, fontsize=6.5, color="gray")
def savefig(name, rect=(0, .04, 1, 1)):
    caption(plt.gcf()); plt.tight_layout(rect=rect); plt.savefig(FIG / f"{name}.png", dpi=150); plt.close()

_AUDIT = []   # 전처리 단계별 n 기록 (0_audit.py 가 읽음)
def _log(step, d24, d25):
    _AUDIT.append({"단계": step, "2024 n": len(d24), "2025 n": len(d25), "합계 n": len(d24)+len(d25),
                   "가중 모집단(만)": round((d24[W].sum()+d25[W].sum())/1e4, 1) if W in d24 else np.nan})

def load_all():
    raw = {}
    for y in (2024, 2025):
        d = pd.read_csv(DATA / f"외래관광객조사_{y}_데이터.csv", encoding="cp949"); d["year"] = y; raw[y] = d
    _log("원자료", raw[2024], raw[2025])
    dfs = {}
    for y, d in raw.items():
        d = d[d.Q1.isin([1, 2])].copy()                          # 여가·위락 + 지인방문 (고려문항 조사대상)
        d["first_visit"] = (d.RVIT == 1).astype(int)
        d["nat_grp"]     = d.D_NAT.map(survey_group)
        for c in ACT:
            d[f"part_{c}"] = d[f"Q8a{c:02d}"].notna().astype(int)                              # 참여 (복수응답)
            d[f"cons_{c}"] = d[["Q3_1a1","Q3_1a2","Q3_1a3"]].eq(c).any(axis=1).astype(int)     # 고려 (상위 3개)
            d[f"sig3_{c}"] = d[["Q8_1a1","Q8_1a2","Q8_1a3"]].eq(c).any(axis=1).astype(int)     # 대표경험 (만족 상위 3개)
            if f"Q12a{c:02d}" in d: d[f"sat5_{c}"] = (d[f"Q12a{c:02d}"] == 5).astype(float).where(d[f"Q12a{c:02d}"].notna())  # 매우 만족
        d["h_motive"]    = d[["Q1_1a1","Q1_1a2","Q1_1a3"]].eq(7).any(axis=1).astype(int)       # 한류 계기
        d["trad_motive"] = d[["Q1_1a1","Q1_1a2","Q1_1a3"]].eq(8).any(axis=1).astype(int)       # 전통문화 계기
        dfs[y] = d
    _log("여가·위락+지인방문 (Q1∈{1,2})", dfs[2024], dfs[2025])
    df = pd.concat(dfs.values(), ignore_index=True)
    # 3활동 통합 지표 (130만 계산·부록용)
    cN = df[[f"cons_{c}" for c in TRAD]].sum(axis=1)
    pN = df[[f"part_{c}" for c in TRAD]].where(df[[f"cons_{c}" for c in TRAD]].values == 1).sum(axis=1)
    df["cons_any"] = (cN>0).astype(int); df["part_trad_any"] = df[[f"part_{c}" for c in TRAD]].max(axis=1)
    df["conv"]  = np.where(df.cons_any==1, (pN>0).astype(int), np.nan)
    df["leave"] = ((cN>0) & (pN<cN)).astype(int)                # 계획한 활동 중 하나라도 미실행
    df["cN"], df["pN"] = cN, pN
    cl = pd.Series("비우선고려 미참여", index=df.index)
    cl[(cN>0) & (pN==cN)] = "계획실행"; cl[(cN>0) & (pN<cN)] = "계획미실행"; cl[(cN==0) & (df.part_trad_any==1)] = "비우선고려 참여"
    df["type4"] = cl                                            # 3활동 통합 4상태 (부록)
    # 회귀 공용 파생변수
    df["stay"]     = df["M일HAP"].clip(upper=60)                # 체류일수 (60일 상한)
    df["log_stay"] = np.log(df.stay.clip(lower=1))
    ok = df.log_stay.notna()
    df["log_stay_c"] = df.log_stay - wm(df.loc[ok, "log_stay"], df.loc[ok, W])   # 가중평균 중심화
    df["TYPl"]     = df.TYP.map({1:"개별", 2:"에어텔", 3:"단체"})
    df["yr25"]     = (df.year==2025).astype(int)
    df["w_norm"]   = df[W] / df[W].mean()
    for step, mask in [("국적 유효", df.nat_grp.notna()), ("성별·연령·여행형태 유효", df.D_SEX.notna() & df.D_AGE.notna() & df.TYPl.notna()),
                       ("체류일수 유효", df.stay.notna())]:
        _log(step, df[mask & (df.year==2024)], df[mask & (df.year==2025)])
    return df

TYPE4 = ["계획실행", "계획미실행", "비우선고려 참여", "비우선고려 미참여"]
TCOL  = {"계획실행":"#27ae60", "계획미실행":"#c0392b", "비우선고려 참여":"#3498db", "비우선고려 미참여":"#d5d8dc"}

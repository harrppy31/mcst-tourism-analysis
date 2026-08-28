# -*- coding: utf-8 -*-
"""공용: 데이터 로드, 파생변수, 헬퍼. 모든 2_x 스크립트가 import."""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except ImportError:
    pass
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = "Malgun Gothic"   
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
TRAD = [5, 6, 7]             # 전통·역사 3활동
NATG = {1:"중화권",3:"중화권",5:"중화권",2:"일본",
        6:"동남아",7:"동남아",8:"동남아",9:"동남아",10:"동남아",13:"동남아",
        4:"구미주",11:"구미주",14:"구미주",15:"구미주",16:"구미주",18:"구미주",19:"구미주"}
CAP = "모집단: 외래관광객조사 여가·위락 및 지인방문 목적 응답자(가중치 적용) · 분석 기간: 2024–2025"

def wm(s, w):
    return np.average(s, weights=w)

def caption(fig):
    fig.text(0.01, 0.01, CAP, fontsize=6.5, color="gray")

def load_all():
    dfs = []
    for y in (2024, 2025):
        d = pd.read_csv(DATA / f"외래관광객조사_{y}_데이터.csv", encoding="cp949")
        d["year"] = y
        d = d[d.Q1.isin([1, 2])].copy()              # 여가/위락 + 지인방문 (고려문항 조사대상)
        d["first_visit"] = (d.RVIT == 1).astype(int)
        d["nat_grp"] = d.D_NAT.astype(float).astype(int).map(NATG).fillna("기타")
        for c in ACT:
            d[f"part_{c}"] = d[f"Q8a{c:02d}"].notna().astype(int)                              # 참여
            d[f"cons_{c}"] = d[["Q3_1a1","Q3_1a2","Q3_1a3"]].eq(c).any(axis=1).astype(int)     # 고려(top3)
            d[f"sig3_{c}"] = d[["Q8_1a1","Q8_1a2","Q8_1a3"]].eq(c).any(axis=1).astype(int)     # 만족(top3)
        d["h_motive"]    = d[["Q1_1a1","Q1_1a2","Q1_1a3"]].eq(7).any(axis=1).astype(int)       # 한류 계기
        d["trad_motive"] = d[["Q1_1a1","Q1_1a2","Q1_1a3"]].eq(8).any(axis=1).astype(int)       # 전통문화 계기
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    # 사람단위 클러스터 (전통·역사 3활동)
    cN = df[[f"cons_{c}" for c in TRAD]].sum(axis=1)
    pN = df[[f"part_{c}" for c in TRAD]].where(df[[f"cons_{c}" for c in TRAD]].values == 1).sum(axis=1)
    pAny = df[[f"part_{c}" for c in TRAD]].max(axis=1)
    cl = pd.Series("비관여형", index=df.index)
    cl[(cN>0) & (pN==cN)] = "완전실행형"
    cl[(cN>0) & (pN>0) & (pN<cN)] = "부분이탈형"
    cl[(cN>0) & (pN==0)] = "완전이탈형"
    cl[(cN==0) & (pAny==1)] = "현지유입형"
    df["cluster"] = cl
    df["cN"], df["pN"] = cN, pN
    df["cons_any"] = (cN>0).astype(int)
    df["part_trad_any"] = pAny
    df["conv"] = np.where(df.cons_any==1, (pN>0).astype(int), np.nan)
    df["leave"] = ((cN>0) & (pN<cN)).astype(int)     # 이탈 경험(완전+부분)
    return df

CORD = ["완전실행형","부분이탈형","완전이탈형","현지유입형","비관여형"]
CCOL = {"완전실행형":"#27ae60","부분이탈형":"#f1c40f","완전이탈형":"#c0392b",
        "현지유입형":"#3498db","비관여형":"#d5d8dc"}
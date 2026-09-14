# -*- coding: utf-8 -*-
"""카드 공용: 조각 읽기(대용량), 시군구 표기 통일, 국적권(country_mapping), 업종 제외. 2_7_card.py 가 import.
   파일: data/신한카드데이터/신한카드_2개년.csv (국적|가맹시|가맹구|GB3|GB2|TA_YM|DAW_CCD_R|APV_TS_DL_TM_R|VLM|USEC)"""
from common import *
from country_mapping import card_standard, card_group, NATS

CARD_FILE = ROOT / "data" / "신한카드데이터" / "신한카드_2개년.csv"
PERIOD = (202401, 202512)
EXCLUDE_GB3 = ["교통", "의료"]        # 교통: 결제지≠체류지 / 의료: 의료관광 (팀 전처리 기준)
METRO = {"서울", "경기", "인천"}

def _sep():
    with open(CARD_FILE, encoding="utf-8-sig") as f:
        return "|" if "|" in f.readline() else ","

def norm_sgg(ch):
    """카드 시군구 표기 통일: 세종 결측코드 제거, 군위군→경북(편입 전), 인천 남구→미추홀구"""
    ch = ch[ch.가맹구 != "."].copy()
    ch.loc[ch.가맹구 == "군위군", "가맹시"] = "경북"
    ch.loc[(ch.가맹시 == "인천") & (ch.가맹구 == "남구"), "가맹구"] = "미추홀구"
    ch["SGG"] = ch.가맹시 + " " + ch.가맹구
    return ch

def read_card(usecols=None, period=PERIOD, chunksize=1_000_000, exclude=True):
    parts = []
    for ch in pd.read_csv(CARD_FILE, sep=_sep(), chunksize=chunksize, encoding="utf-8-sig", dtype={"TA_YM": int, "VLM": float, "USEC": float}):
        ch = ch[(ch.TA_YM >= period[0]) & (ch.TA_YM <= period[1])]
        if exclude: ch = ch[~ch.GB3.isin(EXCLUDE_GB3)]
        if len(ch) == 0: continue
        for c in ["가맹시", "가맹구", "GB3", "GB2", "국적"]: ch[c] = ch[c].astype(str).str.strip()
        ch = norm_sgg(ch)
        ch["국적"] = ch.국적.map(card_standard); ch["nat7"] = ch.국적.map(card_group)
        ch["year"] = ch.TA_YM // 100
        if usecols: ch = ch[usecols]
        parts.append(ch)
    return pd.concat(parts, ignore_index=True)

CAP_CARD = "자료: 신한카드 외국인 카드 이용 데이터(가맹점 소재 시군구 · 카드 발급국 기준, 교통·의료 제외) · 2024.1–2025.12"
def savefig_card(name, rect=(0, .04, 1, 1)):
    plt.gcf().text(0.01, 0.01, CAP_CARD, fontsize=6.5, color="gray"); plt.tight_layout(rect=rect); plt.savefig(FIG/f"{name}.png", dpi=150); plt.close()

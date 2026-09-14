# -*- coding: utf-8 -*-
"""국적 매핑 한 곳. 설문(D_NAT 코드)과 카드(국가명) 둘 다 여기서 같은 7국적권으로 간다.
   부록 표: mapping_table() → tabA_country_mapping.csv"""
import pandas as pd

NATS = ["중국", "일본", "대만·홍콩", "동남아", "미주", "유럽", "기타"]

# 표준 국가명 → 국적권 (설문 21개 코드 기준. 러시아는 관광공사 권역 관행에 따라 유럽)
COUNTRY_TO_GROUP = {
    "중국":"중국", "일본":"일본", "대만":"대만·홍콩", "홍콩":"대만·홍콩",
    "태국":"동남아", "베트남":"동남아", "말레이시아":"동남아", "필리핀":"동남아", "싱가포르":"동남아", "인도네시아":"동남아",
    "미국":"미주", "캐나다":"미주",
    "영국":"유럽", "독일":"유럽", "프랑스":"유럽", "러시아":"유럽",
    "호주":"기타", "몽골":"기타", "인도":"기타", "중동":"기타", "기타":"기타"}

# 설문 D_NAT 코드 → 표준 국가명 (2025 코드북)
SURVEY_CODE = {1:"중국", 2:"일본", 3:"대만", 4:"미국", 5:"홍콩", 6:"태국", 7:"베트남", 8:"말레이시아", 9:"필리핀",
               10:"싱가포르", 11:"러시아", 12:"중동", 13:"인도네시아", 14:"캐나다", 15:"호주", 16:"영국", 17:"몽골",
               18:"독일", 19:"프랑스", 20:"인도", 97:"기타"}

# 카드 국가명 표기 변형 → 표준 국가명
CARD_ALIAS = {"싱가폴":"싱가포르", "말레이지아":"말레이시아", "몽고":"몽골", "아랍에미레이트":"아랍에미리트",
              "오스트레일리아":"호주", "타이완":"대만", "미합중국":"미국", "타이":"태국",
              "러시아연방":"러시아", "홍콩(중국)":"홍콩", "영국(UK)":"영국"}

def survey_group(code):
    try: return COUNTRY_TO_GROUP.get(SURVEY_CODE.get(int(float(code)), "기타"), "기타")
    except (TypeError, ValueError): return "기타"

def card_standard(name):
    s = str(name).strip(); return CARD_ALIAS.get(s, s)

def card_group(name):
    return COUNTRY_TO_GROUP.get(card_standard(name), "기타")

def mapping_table(card_names=None):
    """부록용: 원자료 표기 → 표준명 → 국적권. card_names는 카드에 실제 나온 국가명 목록."""
    rows = [{"자료":"설문", "원자료":f"D_NAT={k}", "표준명":v, "국적권":COUNTRY_TO_GROUP.get(v,"기타")} for k, v in SURVEY_CODE.items()]
    for n in (card_names or []):
        rows.append({"자료":"카드", "원자료":n, "표준명":card_standard(n), "국적권":card_group(n)})
    return pd.DataFrame(rows)

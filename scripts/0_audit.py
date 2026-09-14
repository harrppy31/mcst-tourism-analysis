# -*- coding: utf-8 -*-
"""0. 전처리 감사(audit): 재현성 표 세 개
   tabA_audit_steps.csv    단계별 n·가중 모집단 (원자료 → Q1 필터 → 유효 → 회귀 완전사례)
   tabA_country_mapping.csv 설문 코드·카드 국가명 → 표준명 → 국적권
   tabA_base_cells.csv      회귀 기준범주 raw n (일본·재방문·개별·남성·60대 이상·2024)"""
from common import *
import common
from country_mapping import mapping_table

df = load_all()
cc = df.dropna(subset=["nat_grp", "TYPl", "D_SEX", "D_AGE", "stay"])
common._log("회귀 완전사례 (체류 포함)", cc[cc.year==2024], cc[cc.year==2025])
audit = pd.DataFrame(common._AUDIT); audit["제외 n"] = audit["합계 n"].shift(1) - audit["합계 n"]
audit.to_csv(TAB/"tabA_audit_steps.csv", index=False, encoding="utf-8-sig")
print("[전처리 단계]\n", audit.to_string(index=False))

card_names = None
try:
    from card_common import CARD_FILE, _sep
    card_names = sorted(pd.read_csv(CARD_FILE, sep=_sep(), usecols=["국적"], encoding="utf-8-sig").국적.astype(str).str.strip().unique())
except Exception as e:
    print("카드 국가명 생략:", e)
mt = mapping_table(card_names); mt.to_csv(TAB/"tabA_country_mapping.csv", index=False, encoding="utf-8-sig")
print("\n[국적 매핑]\n", mt.to_string(index=False))

base = pd.DataFrame([
    {"변수":"국적권", "기준":"일본", "raw n": int((df.nat_grp=="일본").sum())},
    {"변수":"방문이력", "기준":"재방문", "raw n": int((df.first_visit==0).sum())},
    {"변수":"여행형태", "기준":"개별", "raw n": int((df.TYPl=="개별").sum())},
    {"변수":"성별", "기준":"남성", "raw n": int((df.D_SEX==1).sum())},
    {"변수":"연령대", "기준":"60대 이상", "raw n": int((df.D_AGE==AGE_BASE).sum())},
    {"변수":"연도", "기준":"2024", "raw n": int((df.year==2024).sum())}])
base.to_csv(TAB/"tabA_base_cells.csv", index=False, encoding="utf-8-sig")
print("\n[기준범주 raw n]\n", base.to_string(index=False))
print("\n0 완료: tabA_audit_steps, tabA_country_mapping, tabA_base_cells")

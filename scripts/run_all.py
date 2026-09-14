# -*- coding: utf-8 -*-
"""전체 실행: 본 분석(0 → 2.2 ~ 2.7) → 서비스 모형(3.1) → 부록 진단(A). 하나라도 실패하면 거기서 멈춘다."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["0_audit.py", "2_2_trend_decomposition.py", "2_3_funnel.py", "2_4_typology_model.py", "2_5_satisfaction.py",
         "2_6_hallyu.py", "2_7_card.py", "A_diagnostics.py", "3_1_person_score.py", "3_2_place_score.py", "3_3_site_score.py", "3_4_recommendation.py", "app.py"]

for f in ORDER:
    print(f"\n{'='*20} {f} {'='*20}", flush=True)
    subprocess.run([sys.executable, str(HERE / f)], check=True)
print("\n전체 완료")
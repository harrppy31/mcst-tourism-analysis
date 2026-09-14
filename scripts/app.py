# -*- coding: utf-8 -*-
"""추천 프로토타입 (Streamlit).  실행: streamlit run app.py
   3_1_model.pkl(사람 점수) · tab3_2_1_place_score.csv(장소 점수·활동구성비·좌표)를 읽어
   S(i,j) = A(i,j) × Q(j) × D(i,j) 로 상위 3곳을 보여준다. A = Σ w_jv·P_v(i), Q = 0.5·입장객 + 0.5·외국인소비, D = 1 − 거리 백분위."""
import streamlit as st, pandas as pd, numpy as np, pickle, patsy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; TAB = ROOT/"outputs"/"tables"
NATS = ["일본","중국","대만·홍콩","동남아","미주","유럽","기타"]
AGE = {"15~19세":1, "20대":2, "30대":3, "40대":4, "50대":5, "60대 이상":6}
ACT_COLS = ["고궁·역사유적","전통문화체험","박물관·전시관"]   # w_지점_* 열과 짝
P_KEY = {"고궁·역사유적":"고궁·역사유적지", "전통문화체험":"전통문화체험", "박물관·전시관":"박물관·전시관"}

@st.cache_resource
def load():
    Q = pd.read_csv(TAB/"tab3_2_1_place_score.csv", encoding="utf-8-sig")
    cen = pd.read_csv(TAB/"tab3_2_2_sgg_centroid.csv", encoding="utf-8-sig")
    site = pd.read_csv(TAB/"tab3_4_1_sites.csv", encoding="utf-8-sig")      # 지점 추천용
    with open(TAB/"3_1_model.pkl","rb") as f: M = pickle.load(f)
    di = patsy.dmatrix(M["formula"], M["ref_frame"], return_type="dataframe").design_info
    return Q, cen, site, M, di
Q, cen, SITE, M, DI = load()

st.set_page_config(page_title="전통·역사 관광 추천", layout="centered")
st.title("한류 관심 관광객을 위한 전통·역사 관광 추천")
st.caption("외래관광객조사(2024–2025) · 신한카드 외국인 소비 · 주요관광지점 입장객통계 기반")

c1, c2 = st.columns(2)
with c1:
    nat = st.selectbox("국적", NATS); sex = st.radio("성별", ["남성","여성"], horizontal=True)
    age = st.selectbox("연령대", list(AGE), index=2)
with c2:
    typ = st.selectbox("여행 형태", ["개별","에어텔","단체"]); first = st.radio("방문 경험", ["첫 방문","재방문"], horizontal=True)
    stay = st.slider("총 체류일수", 1, 14, 5)
here = st.selectbox("지금 머무는 지역", sorted(set(cen.SGG) & set(Q.SGG)), index=0)
st.text_input("좋아하는 K-콘텐츠 / 아티스트 (선택 — 향후 확장, 현재 점수 미반영)", placeholder="예: 케이팝 데몬 헌터스")

def person_scores(u):
    row = pd.DataFrame([{"nat_grp":u["국적"], "first_visit":u["첫방문"], "TYPl":u["여행형태"], "D_SEX":u["성별"],
                         "D_AGE":u["연령대"], "log_stay_c":np.log(u["체류일"])-M["log_stay_mean"]}])
    X = np.asarray(patsy.build_design_matrices([DI], row)[0])
    return {k: float(1/(1+np.exp(-(X @ m["params"].values)))[0]) for k, m in M["models"].items()}
def haversine(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2); dp,dl=p2-p1,np.radians(o2-o1)
    return 2*R*np.arcsin(np.sqrt(np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2))

if st.button("추천 받기", type="primary"):
    u = {"국적":nat, "체류일":stay, "여행형태":typ, "첫방문":1 if first=="첫 방문" else 0, "성별":1 if sex=="남성" else 2, "연령대":AGE[age], "체류지역":here}
    p = person_scores(u); q = Q.copy()
    wc = [f"w_지점_{c}" for c in ACT_COLS]
    q["A"] = sum(q[f"w_지점_{c}"]*p[P_KEY[c]] for c in ACT_COLS); q.loc[q[wc].sum(axis=1)==0, "A"] = p["전통 활동 전체"]
    q["Q"] = (0.7*q.R + 0.3*q.B).clip(0, 1)   # 자원 규모 + 불균형 보정
    o = cen[cen.SGG==here].iloc[0]; q["거리km"] = haversine(o.lat, o.lon, q.lat.values, q.lon.values)
    lim = 50 if stay <= 5 else (150 if stay <= 7 else None)       # ① 체류일수별 이동 가능 반경
    if lim is not None:
        w_ = q[q.거리km <= lim]; q = w_ if len(w_) >= 3 else q.nsmallest(3, "거리km")
    q["S"] = q.A*q.Q                                              # ② 후보 안에서 A×Q 순위
    top = q.sort_values(["S","거리km"], ascending=[False,True]).head(3)
    st.subheader(f"추천 {len(top)}곳" + (f"  ·  {lim}km 이내 {len(q)}곳 중" if lim else f"  ·  전국 {len(q)}곳 중"))
    for rk, (_, r) in enumerate(top.iterrows(), 1):
        best = max(ACT_COLS, key=lambda c: r[f"w_지점_{c}"]*p[P_KEY[c]])
        why = [f"{best} 중심", f"{r.거리km:.0f}km", ("외국인 방문 여지 큼" if r.B >= .6 else "이미 외국인이 많이 찾는 곳"),
               "당일 이동 가능" if r.거리km<=60 else ("1박 권장" if r.거리km<=150 else "장기 체류자용")]
        st.markdown(f"**{rk}. {r.SGG}**  —  추천지수 {r.S:.3f}")
        st.caption(" · ".join(why) + f"   (활동 적합도 {r.A:.2f} × 장소 추천가능성 {r.Q:.2f})")
        sl = SITE[SITE.SGG == r.SGG].copy()                                   # 지역 안 지점 추천
        if len(sl):
            sl["T"] = sl.분류.map(lambda c: p[P_KEY[c]]) * sl.규모
            for _, x in sl.nlargest(3, "T").iterrows():
                st.write(f"　· **{x.관광지}** — {x.분류}, 연 {x.입장객/1e4:.0f}만 명")
    st.map(top.rename(columns={"lat":"latitude","lon":"longitude"})[["latitude","longitude"]])
    with st.expander("이 사람의 활동 유형별 참여 예측확률"):
        st.table(pd.DataFrame({"활동": list(p), "예측확률": [f"{v*100:.1f}%" for v in p.values()]}).set_index("활동"))
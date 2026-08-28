# -*- coding: utf-8 -*-
"""2.3 퍼널 진단: 활동별 퍼널 + 사람단위 퍼널 + 미실현 수요"""
from common import *

df = load_all()

# ---- 표 2-3-1 & 그림 2-3-1: 활동별 퍼널 (가로 막대 3단 x 활동) ----
rows = {}
for c in TRAD:
    g = df[df.year==2025]
    cons = g[f"cons_{c}"]==1; part = cons & (g[f"part_{c}"]==1)
    rows[ACT[c]] = {"고려": g.loc[cons, W].sum()/1e4,
                    "참여": g.loc[part, W].sum()/1e4,
                    "대표경험": g.loc[part & (g[f"sig3_{c}"]==1), W].sum()/1e4}
fun = pd.DataFrame(rows).T
fun["전환율%"] = fun.참여/fun.고려*100; fun["정착률%"] = fun.대표경험/fun.참여*100
fun["이탈(만건)"] = fun.고려-fun.참여
fun.round(1).to_csv(TAB/"tab2_3_1_funnel_2025.csv", encoding="utf-8-sig")
print("[활동별 퍼널 2025(만)]\n", fun.round(1))

# 중앙정렬 퍼널: 단계별 낙차가 좌우 대칭 폭으로 보이는 실무형 퍼널 차트
fig, axes = plt.subplots(1, 3, figsize=(12,4.2), sharex=True)
stages = ["고려","참여","대표경험"]; scol = ["#aed6f1","#5dade2","#21618c"]
for ax, (a, r) in zip(axes, fun.iterrows()):
    for i, (st, col) in enumerate(zip(stages, scol)):
        v = r[st]
        ax.barh(2-i, v, left=-v/2, color=col, height=.72)
        if v > fun.고려.max()*.45:   # 넓은 막대: 내부 라벨
            ax.text(0, 2-i, f"{st}  {v:.0f}만", ha="center", va="center",
                    fontsize=9.5, color="white" if i==2 else "#1b2631", fontweight="bold")
        else:                        # 좁은 막대: 외부 라벨
            ax.text(v/2 + fun.고려.max()*.03, 2-i, f"{st}  {v:.0f}만", ha="left",
                    va="center", fontsize=9.5, color="#1b2631", fontweight="bold")
    ax.annotate(f"이탈 {r['이탈(만건)']:.0f}만 건", xy=(r["고려"]/2, 1.5),
                fontsize=9, color="#c0392b", fontweight="bold", ha="left")
    ax.set_title(f"{a} (전환율 {r['전환율%']:.0f}%)", fontsize=10.5)
    ax.set_xlim(-fun.고려.max()*.62, fun.고려.max()*.62)
    ax.set_yticks([]); ax.set_xticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
plt.suptitle("활동별 Heritage Experience Funnel (2025, 가중 만 명)")
caption(fig); plt.tight_layout(rect=[0,.05,1,.95])
plt.savefig(FIG/"fig2_3_1_activity_funnel.png", dpi=150); plt.close()

# ---- 그림 2-3-2: 사람단위 퍼널 (단계 막대 + 분해) ----
g = df[df.year==2025]
tot = g[W].sum()/1e4
consn = g.loc[g.cons_any==1, W].sum()/1e4
parts = {t: g.loc[g.cluster==t, W].sum()/1e4 for t in ["완전실행형","부분이탈형","완전이탈형"]}
fig, ax = plt.subplots(figsize=(8,5))
ax.bar("여가목적\n방한객", tot, color="#d5d8dc")
ax.bar("전통·역사 활동\n고려자", consn, color="#5dade2")
bot = 0
for t in ["완전실행형","부분이탈형","완전이탈형"]:
    ax.bar("고려자의\n실행 결과", parts[t], bottom=bot, color=CCOL[t], label=t)
    bot += parts[t]
ax.text(0, tot+25, f"{tot:,.0f}만", ha="center", fontweight="bold")
ax.text(1, consn+25, f"{consn:,.0f}만 (33%)", ha="center", fontweight="bold")
ax.text(2, bot+25, f"이탈 경험 {parts['부분이탈형']+parts['완전이탈형']:.0f}만", ha="center",
        fontweight="bold", color="#c0392b")
ax.set_ylabel("만 명"); ax.legend(fontsize=8)
ax.set_title("사람단위 퍼널: 고려는 있으나 실행이 무너진다 (2025)")
caption(fig); plt.tight_layout(rect=[0,.04,1,1])
plt.savefig(FIG/"fig2_3_2_person_funnel.png", dpi=150); plt.close()

# ---- 표 2-3-2 & 그림 2-3-3: 미실현 수요 (초/재방문 누적 막대) ----
rows = []
for y in (2024,2025):
    for fvv, lab in [(1,"첫방문"),(0,"재방문")]:
        m = (df.year==y)&(df.first_visit==fvv)&(df.leave==1)
        rows.append({"year":y,"방문차수":lab,"만명":df.loc[m,W].sum()/1e4})
un = pd.DataFrame(rows).pivot(index="year",columns="방문차수",values="만명")[["첫방문","재방문"]]
un.round(1).to_csv(TAB/"tab2_3_2_unrealized.csv", encoding="utf-8-sig")
ax = un.plot(kind="bar", stacked=True, figsize=(6,4.5), rot=0,
             color={"첫방문":"#c0392b","재방문":"#e8b4ac"}, width=.5)
for y_, r in un.iterrows():
    ax.text(list(un.index).index(y_), r.sum()+2, f"{r.sum():.0f}만 명", ha="center", fontweight="bold")
ax.set_title("미실현 수요(이탈 경험자) 규모와 구성"); ax.set_ylabel("만 명"); ax.set_xlabel("")
caption(plt.gcf()); plt.tight_layout(rect=[0,.05,1,1])
plt.savefig(FIG/"fig2_3_3_unrealized.png", dpi=150); plt.close()
print("\n[미실현 수요(만)]\n", un.round(0))
print("\n2.3 완료: fig2_3_1~3, tab2_3_1~2")
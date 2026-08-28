# -*- coding: utf-8 -*-
"""2.6 타깃 세그먼트: 전환율 x 규모 우선순위"""
from common import *

df = load_all()
d = df[df.cons_any==1].copy()
d["TYPl"] = d.TYP.map({1:"개별",2:"에어텔",3:"단체"})
d["visit"] = np.where(d.first_visit==1, "첫방문", "재방문")

seg = d.groupby(["nat_grp","visit","TYPl"]).apply(lambda x: pd.Series({
    "전환율": wm(x.conv, x[W])*100,
    "고려자(만/2년)": x[W].sum()/1e4,
    "n": len(x)}))
seg = seg[seg.n>=100].sort_values("전환율")
seg.round(1).to_csv(TAB/"tab2_6_1_segments.csv", encoding="utf-8-sig")
print("[세그먼트 전환율]\n", seg.round(1))

# ---- 그림 2-6-1: 세그먼트 전환율 (정렬 가로 막대, 규모 주석) ----
lab = [f"{a}·{v}·{t}" for a,v,t in seg.index]
colors = ["#c0392b" if "중화권" in l and "개별" in l else "#5dade2" for l in lab]
# 롤리팝 차트: 다항목 순위 비교를 막대보다 가볍게
avg = wm(d.conv, d[W])*100
fig, ax = plt.subplots(figsize=(8,6.5))
ax.axvline(avg, color="gray", ls="--", lw=1)
ax.text(avg+.4, len(lab)-.4, f"전체 평균 {avg:.0f}%", fontsize=8, color="gray")
for i, (l, v, sz, col) in enumerate(zip(lab, seg["전환율"], seg["고려자(만/2년)"], colors)):
    ax.hlines(i, avg, v, color=col, lw=2, alpha=.85)
    ax.plot(v, i, "o", color=col, ms=max(6, sz/9))
    ax.text(v + (1.2 if v>=avg else -1.2), i, f"{v:.0f}% ({sz:.0f}만)",
            va="center", ha="left" if v>=avg else "right", fontsize=7.5)
ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab, fontsize=8)
ax.set_xlim(48, 102); ax.set_xlabel("전환율(%) — 점 크기 = 고려자 규모")
ax.set_title("세그먼트별 참여 전환율: 평균과의 거리 (고려자 기준, 2024–2025 합산)")
ax.spines[["top","right"]].set_visible(False)
caption(fig); plt.tight_layout(rect=[0,.04,1,1])
plt.savefig(FIG/"fig2_6_1_segment_bars.png", dpi=150); plt.close()

# ---- 그림 2-6-2: 우선순위 매트릭스 (전환율 x 규모 산점) ----
fig, ax = plt.subplots(figsize=(7.5,6))
ax.scatter(seg["고려자(만/2년)"], seg["전환율"],
           s=seg["고려자(만/2년)"]*2.5, c=colors, alpha=.75)
for (a,v,t), r in seg.iterrows():
    ax.annotate(f"{a}·{v[0]}·{t[0]}", (r["고려자(만/2년)"], r["전환율"]), fontsize=7,
                xytext=(4,3), textcoords="offset points")
ax.axhline(avg, color="k", ls="--", lw=.7)
ax.axvline(seg["고려자(만/2년)"].median(), color="k", ls="--", lw=.7)
ax.set_xlabel("고려자 규모(만 명, 2년 합산)"); ax.set_ylabel("전환율(%)")
ax.set_title("개입 우선순위 매트릭스: 낮은 전환율 x 큰 규모 = 1순위(우하단)")
caption(fig); plt.tight_layout(rect=[0,.04,1,1])
plt.savefig(FIG/"fig2_6_2_matrix.png", dpi=150); plt.close()
print("\n2.6 완료: fig2_6_1~2, tab2_6_1")
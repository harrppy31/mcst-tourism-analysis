# -*- coding: utf-8 -*-
"""2.3 어디서 끊기는가: 활동별 순차 퍼널(상위 고려 → 고려자 중 참여 → 참여자 중 대표경험) + 활동별 고려×참여 2×2 + 미실현 수요
   tab2_3_1 퍼널(두 해) / tab2_3_2 2×2 상태 / tab2_3_2b 상태 변화 / tab2_3_3 미실현 수요
   fig2_3_1 퍼널 / fig2_3_2 고려율·전환율 변화 / fig2_3_3 2×2 누적막대 / fig2_3_4 사람단위 퍼널 / fig2_3_5 미실현 수요
   ※ 퍼널의 '고려 후 참여'는 고려자 중 참여자. 전체 참여율(비고려 참여 포함)은 별도 열."""
from common import *

df = load_all()

# ---- 표 2-3-1: 순차 퍼널, 두 해 ----
rows = []
for y in (2024, 2025):
    g = df[df.year==y]; tot = g[W].sum()
    for c in TRAD:
        cons = g[f"cons_{c}"]==1; part = cons & (g[f"part_{c}"]==1); sig = part & (g[f"sig3_{c}"]==1)
        n_c, n_p, n_s = g.loc[cons,W].sum(), g.loc[part,W].sum(), g.loc[sig,W].sum()
        rows.append({"year":y, "활동":NAME[c],
                     "상위 고려(만)":n_c/1e4, "고려 후 참여(만)":n_p/1e4, "고려·참여 후 대표경험(만)":n_s/1e4,
                     "고려율%":n_c/tot*100, "전체 참여율%":wm(g[f"part_{c}"], g[W])*100,
                     "전환율%(고려→참여)":n_p/n_c*100, "대표경험화율%(참여→대표)":n_s/n_p*100, "계획미실행(만)":(n_c-n_p)/1e4})
fun = pd.DataFrame(rows).set_index(["활동","year"]).round(1)
fun.to_csv(TAB/"tab2_3_1_funnel_by_year.csv", encoding="utf-8-sig"); print("[활동별 순차 퍼널]\n", fun)

# ---- 그림 2-3-1: 중앙정렬 퍼널 (2025) ----
f25 = fun.xs(2025, level="year")
fig, axes = plt.subplots(1, 3, figsize=(12,4.2), sharex=True)
stages = [("상위 고려(만)","상위 고려"),("고려 후 참여(만)","고려 후 참여"),("고려·참여 후 대표경험(만)","대표경험")]; scol = ["#aed6f1","#5dade2","#21618c"]
mx = f25["상위 고려(만)"].max()
for ax, (a, r) in zip(axes, f25.iterrows()):
    for i, ((col_, st), colr) in enumerate(zip(stages, scol)):
        v = r[col_]; ax.barh(2-i, v, left=-v/2, color=colr, height=.72)
        if v > mx*.45: ax.text(0, 2-i, f"{st}  {v:.0f}만", ha="center", va="center", fontsize=9.5, color="white" if i==2 else "#1b2631", fontweight="bold")
        else:          ax.text(v/2 + mx*.03, 2-i, f"{st}  {v:.0f}만", ha="left", va="center", fontsize=9.5, color="#1b2631", fontweight="bold")
    ax.annotate(f"계획미실행 {r['계획미실행(만)']:.0f}만", xy=(r["상위 고려(만)"]/2, 1.5), fontsize=9, color="#c0392b", fontweight="bold")
    ax.set_title(f"{a} (전환율 {r['전환율%(고려→참여)']:.0f}%)", fontsize=10.5)
    ax.set_xlim(-mx*.62, mx*.62); ax.set_yticks([]); ax.set_xticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
plt.suptitle("활동별 순차 퍼널 (2025, 가중 만 명): 상위 고려 → 고려자 중 참여 → 참여자 중 대표경험")
savefig("fig2_3_1_activity_funnel", rect=(0,.05,1,.95))

# ---- 그림 2-3-2: 고려율·전환율 2024→2025 ----
fig, axes = plt.subplots(1, 2, figsize=(10,3.6))
for ax, col_, ttl in zip(axes, ["고려율%","전환율%(고려→참여)"], ["여행 전 상위 고려율(%)","고려→참여 전환율(%)"]):
    for i, c in enumerate(TRAD):
        a, b = fun.loc[(NAME[c],2024),col_], fun.loc[(NAME[c],2025),col_]
        ax.plot([a,b],[i,i], color="#bdc3c7", lw=3, zorder=1)
        ax.plot(a,i,"o",color="#95a5a6",ms=10,zorder=2); ax.plot(b,i,"o",color="#c0392b" if b<a else "#27ae60",ms=10,zorder=2)
        ax.text(max(a,b)+(1.2 if "고려율" in col_ else 2), i, f"{a:.1f} → {b:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(3)); ax.set_yticklabels([NAME[c] for c in TRAD]); ax.set_title(ttl, fontsize=10.5); ax.spines[["top","right"]].set_visible(False)
axes[0].set_xlim(0, 32); axes[1].set_xlim(45, 100)
plt.suptitle("고궁은 고려 단계만, 전통문화체험은 고려와 전환 모두 나빠졌다 (2024 → 2025)")
savefig("fig2_3_2_stage_change", rect=(0,.05,1,.93))

# ---- 표 2-3-2 & 그림 2-3-3: 활동별 고려 × 참여 2×2 (raw n 포함, 활동×연도 합 100%) ----
def status(cons, part):
    return np.select([(cons==1)&(part==1), (cons==1)&(part==0), (cons==0)&(part==1)], TYPE4[:3], default=TYPE4[3])
rows = []
for c in TRAD:
    st_ = status(df[f"cons_{c}"], df[f"part_{c}"])
    for y in (2024, 2025):
        g = df[df.year==y]; s_ = st_[df.year==y]; tot = g[W].sum()
        for k in TYPE4:
            m = s_==k
            rows.append({"활동":NAME[c], "year":y, "상태":k, "raw_n":int(m.sum()), "weighted_n(만)":g.loc[m,W].sum()/1e4, "weighted_pct":g.loc[m,W].sum()/tot*100})
st2 = pd.DataFrame(rows); st2.round(1).to_csv(TAB/"tab2_3_2_status_2x2.csv", index=False, encoding="utf-8-sig")
delta = st2.pivot_table(index=["활동","상태"], columns="year", values="weighted_pct", sort=False).round(1)
delta["변화(%p)"] = (delta[2025]-delta[2024]).round(1); delta.to_csv(TAB/"tab2_3_2b_status_delta.csv", encoding="utf-8-sig")
print("\n[활동별 2×2 상태 변화(%p)]\n", delta)
fig, ax = plt.subplots(figsize=(9, 5))
xs = [f"{NAME[c].split('·')[0]}\n{y}" for c in TRAD for y in (2024, 2025)]; bottom = np.zeros(6)
for k in TYPE4:
    v = np.array([st2[(st2.활동==NAME[c])&(st2.year==y)&(st2.상태==k)].weighted_pct.iloc[0] for c in TRAD for y in (2024, 2025)])
    ax.bar(xs, v, bottom=bottom, color=TCOL[k], label=k, width=.62)
    for i, (b_, h_) in enumerate(zip(bottom, v)):
        if h_ > 4: ax.text(i, b_+h_/2, f"{h_:.1f}", ha="center", va="center", fontsize=8, color="white" if k != TYPE4[3] else "#2c3e50")
    bottom += v
for i in (1.5, 3.5): ax.axvline(i, color="gray", lw=.6, ls=":")
ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), frameon=False)
ax.set_title("활동별 고려 × 참여 상태 구성 (2024 → 2025, 가중 %)"); ax.spines[["top","right"]].set_visible(False)
savefig("fig2_3_3_status_2x2")

# ---- 그림 2-3-4: 사람단위 퍼널 (3활동 통합, 130만 헤드라인용) ----
g = df[df.year==2025]; tot = g[W].sum()/1e4; consn = g.loc[g.cons_any==1, W].sum()/1e4
done = g.loc[g.type4=="계획실행", W].sum()/1e4; left = g.loc[g.type4=="계획미실행", W].sum()/1e4
fig, ax = plt.subplots(figsize=(7.5,4.8))
ax.bar("여가목적\n방한객", tot, color="#d5d8dc"); ax.bar("전통·역사 활동\n상위 고려자", consn, color="#5dade2")
ax.bar("고려자의\n실행 결과", done, color="#27ae60", label="계획한 활동 모두 실행")
ax.bar("고려자의\n실행 결과", left, bottom=done, color="#c0392b", label="계획한 활동 중 하나 이상 미실행")
ax.text(0, tot+25, f"{tot:,.0f}만", ha="center", fontweight="bold"); ax.text(1, consn+25, f"{consn:,.0f}만 ({consn/tot*100:.0f}%)", ha="center", fontweight="bold")
ax.text(2, done+left+25, f"미실행 {left:.0f}만", ha="center", fontweight="bold", color="#c0392b")
ax.set_ylabel("만 명"); ax.legend(fontsize=8, frameon=False); ax.set_title("사람단위 퍼널: 계획은 했으나 실행하지 못한 인원 (2025)")
ax.spines[["top","right"]].set_visible(False); savefig("fig2_3_4_person_funnel")

# ---- 표 2-3-3 & 그림 2-3-5: 미실현 수요, 연도 × 초/재방문 ----
rows = [{"year":y,"방문차수":lab,"만명":df.loc[(df.year==y)&(df.first_visit==fvv)&(df.leave==1),W].sum()/1e4} for y in (2024,2025) for fvv, lab in [(1,"첫방문"),(0,"재방문")]]
un = pd.DataFrame(rows).pivot(index="year",columns="방문차수",values="만명")[["첫방문","재방문"]]; un["합계"] = un.sum(axis=1)
un.round(1).to_csv(TAB/"tab2_3_3_unrealized.csv", encoding="utf-8-sig")
ax = un[["첫방문","재방문"]].plot(kind="bar", stacked=True, figsize=(6,4.5), rot=0, color={"첫방문":"#c0392b","재방문":"#e8b4ac"}, width=.5)
for i, (y_, r) in enumerate(un.iterrows()): ax.text(i, r["합계"]+2, f"{r['합계']:.0f}만 명", ha="center", fontweight="bold")
ax.set_title("미실현 수요(계획했지만 못 한 사람) 규모와 구성"); ax.set_ylabel("만 명"); ax.set_xlabel(""); ax.legend(frameon=False)
savefig("fig2_3_5_unrealized", rect=(0,.05,1,1))
print("\n[미실현 수요(만)]\n", un.round(0)); print("\n2.3 완료: fig2_3_1~5, tab2_3_1~3")

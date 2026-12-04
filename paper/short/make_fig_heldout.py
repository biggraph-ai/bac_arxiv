import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B=[1,2,4,8]
def load(run):
    g=[json.loads(l) for l in open(f"/tmp/ho/{run}/rows.jsonl")]
    return [r for r in g if r["kind"]=="grid"]
def rate(g,s,b,key):
    xs=[r for r in g if r["system"]==s and r["budget"]==b]
    return 100*sum(bool(r[key]) for r in xs)/len(xs)
C={"bac":"#257de0","b1a":"#f47230","b1":"#00b894","b2":"#f2a600"}
M={"bac":"o","b1a":"s","b1":"^","b2":"v"}
L={"bac":"BAC = B3m","b1a":"B1a (admission only)","b1":"B1 ReAct","b2":"B2 restart"}
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9c9c9c",
                     "axes.labelcolor":"#333","xtick.color":"#555","ytick.color":"#555","font.family":"serif"})
fig,ax=plt.subplots(1,3,figsize=(7.0,2.25))
for i,(run,name) in enumerate([("heldout-5.4","GPT-5.4"),("heldout-5.2","GPT-5.2")]):
    g=load(run); a=ax[i]
    for s in ["b2","b1","b1a","bac"]:
        a.plot(B,[rate(g,s,b,"success") for b in B],color=C[s],marker=M[s],ms=4.5,lw=1.6,label=L[s],
               markeredgecolor="white",markeredgewidth=0.8)
    a.set_title(f"({'ab'[i]}) Pass rate, {name}",fontsize=8.5,loc="left")
    a.set_ylim(-3,103); a.set_ylabel("Pass rate (%)" if i==0 else "")
for run,name,ls in [("heldout-5.4","GPT-5.4","-"),("heldout-5.2","GPT-5.2","--")]:
    g=load(run)
    ax[2].plot(B,[rate(g,"b1",b,"violated") for b in B],color=C["b1"],ls=ls,marker=M["b1"],ms=4.5,lw=1.6,
               markeredgecolor="white",markeredgewidth=0.8,label=f"B1, B2 ({name})")
    if name=="GPT-5.4":
        ax[2].plot(B,[max(rate(g,s,b,"violated") for s in ["bac","b3m","b1a"]) for b in B],color=C["bac"],lw=1.6,
               marker=M["bac"],ms=4.5,markeredgecolor="white",markeredgewidth=0.8,label="BAC, B3m, B1a (both)")
ax[2].set_title("(c) Runs over a cap",fontsize=8.5,loc="left"); ax[2].set_ylim(-3,103); ax[2].set_ylabel("Share of runs (%)")
for a in ax:
    a.set_xscale("log",base=2); a.set_xticks(B); a.set_xticklabels([f"{b}×" for b in B]); a.set_xlabel("Budget (× B1 median usage)")
    a.grid(axis="y",color="#e6e6e6",lw=0.6); a.set_axisbelow(True)
h,l=ax[0].get_legend_handles_labels(); ax[0].legend(h[::-1],l[::-1],frameon=False,fontsize=7,loc="lower right")
ax[2].legend(frameon=False,fontsize=6.5,loc="upper right")
fig.tight_layout(w_pad=1.2); fig.savefig("fig_heldout.pdf"); fig.savefig("fig_heldout.png",dpi=160)

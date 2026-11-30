"""
Robustness to LLM ensemble composition: all judge subsets of size 2-5 (F1/F2/F3 + A1 mean).
"""
import re, itertools, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
warnings.filterwarnings("ignore")
USER_SCORES="data/judge_scores_nine_criteria.xlsx"; PROFILES="data/user_labels_gt1.xlsx"
OUT="results/judge_subsets.xlsx"; THR=0.5; MINJ=2
GT1={"none":0,"low":1,"moderate":2,"high":3}
raw=pd.read_excel(USER_SCORES,index_col=0); raw.index=raw.index.astype(str).str.strip()
pat=re.compile(r"^A([1-9])_(.+)$"); judges=[]
for c in raw.columns:
    m=pat.match(c)
    if m and m.group(2)!="n_llm" and m.group(2) not in judges: judges.append(m.group(2))
X=np.full((len(raw),9,len(judges)),np.nan)
for k in range(9):
    for j,jd in enumerate(judges):
        X[:,k,j]=pd.to_numeric(raw[f"A{k+1}_{jd}"],errors="coerce").values
prof=pd.read_excel(PROFILES); idc=[c for c in prof.columns if c.lower() in("user_id","main_user","user","id")][0]
prof[idc]=prof[idc].astype(str).str.strip()
y=prof.set_index(idc)["risk_level"].astype(str).str.strip().str.lower().map(GT1).reindex(raw.index)
keep=y.notna().values; X,y=X[keep],y[keep].astype(int).values
def fuse(Xs,s):
    nv=np.isfinite(Xs).sum(2); ass=nv>=MINJ
    with np.errstate(all="ignore"):
        if s=="F1_mean": f=np.round(np.nanmean(Xs,2),4)
        elif s=="F2_median": f=np.round(np.round(np.nanmedian(Xs,2),4),2)
        else: f=(np.nansum(Xs>=THR,2)/np.where(nv>0,nv,1)>0.5).astype(float)
    return np.where(ass,f,0.0),ass
def score(Xs,s):
    f,a=fuse(Xs,s); return np.array([f[i][a[i]].mean() if a[i].any() else 0.0 for i in range(len(f))])
def sp(s,yy):
    r=spearmanr(s,yy)[0]; return 0.0 if np.isnan(r) else r
def auc(s,pos):
    pos=np.asarray(pos,bool); n1,n0=pos.sum(),(~pos).sum(); r=rankdata(s); return (r[pos].sum()-n1*(n1+1)/2)/(n1*n0)
def auc_nh(s,yy): m=(yy==0)|(yy==3); return auc(s[m],yy[m]==3)
full={p:score(X,p) for p in("F1_mean","F2_median","F3_majority")}
rows=[]
for size in range(2,6):
    for idx in itertools.combinations(range(len(judges)),size):
        for p in full:
            s=full[p] if size==5 else score(X[:,:,list(idx)],p)
            rows.append(dict(size=size,judges=" + ".join(judges[i] for i in idx),pipeline=p,spearman=sp(s,y),auc_none_vs_high=auc_nh(s,y),rank_agreement_with_full=float(spearmanr(s,full[p])[0])))
d=pd.DataFrame(rows)
summ=d.groupby(["pipeline","size"]).agg(n_subsets=("judges","count"),spearman_min=("spearman","min"),spearman_median=("spearman","median"),spearman_max=("spearman","max"),auc_min=("auc_none_vs_high","min"),auc_max=("auc_none_vs_high","max"),rank_agree_min=("rank_agreement_with_full","min")).round(3).reset_index()
with pd.ExcelWriter(OUT) as w: d.round(4).to_excel(w,"all_subsets",index=False); summ.to_excel(w,"summary",index=False)
pd.set_option("display.width",200); print("judges:",judges,"users",len(y)); print(summ.to_string(index=False))

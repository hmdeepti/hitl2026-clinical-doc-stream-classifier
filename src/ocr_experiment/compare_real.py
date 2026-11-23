"""Compare current OCR vs v2 (+umlaut repair) on all real pages: unknown-word share per scan profile,
and downstream segmentation/classification with 5-fold bundle CV (test split untouched)."""
import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from downstream import *
from umlaut_fix import fix_text
from functools import lru_cache
from umlaut_fix import de, en, med
P,D=load_tables()
old=pd.concat([pd.read_json(f,lines=True) for f in sorted(glob.glob(f'{PROJ}/data/ocr/bundles/*.jsonl'))])
new=pd.concat([pd.read_json(f,lines=True) for f in sorted(glob.glob(f'{PROJ}/data/ocr_v2/bundles/*.jsonl'))])
done=set(new.bundle_id); print('bundles with v2 text:',len(done))
old=old[old.bundle_id.isin(done)]; Pd=P[P.bundle_id.isin(done)]; Dd=D[D.bundle_id.isin(done)]
new['fixed']=new.ocr_text.map(lambda t: fix_text(t) if True else t)
new.loc[new.text_source=='text_layer','fixed']=new.loc[new.text_source=='text_layer','ocr_text']
@lru_cache(maxsize=None)
def unknown(w): return not (w.lower() in med or any(d.lookup(v) for d in (de,en) for v in {w,w.lower(),w.capitalize()}))
Wp=re.compile(r'[A-Za-zÄÖÜäöüß]{2,}')
def unk_share(t):
    ws=Wp.findall(t or ''); return sum(unknown(w) for w in ws)/len(ws) if ws else np.nan
prof=Pd.set_index(['bundle_id','page_id']).profile
rows=[]
for name,frame,col in [('current OCR',old,'ocr_text'),('v2 (text layer + cleanup + best models)',new,'ocr_text'),('v2 + umlaut repair',new,'fixed')]:
    f=frame.copy(); f['profile']=[prof.get((b,p),'blank') for b,p in zip(f.bundle_id,f.page_id)]
    f['unk']=f[col].map(unk_share)
    f['uml_words']=f[col].fillna('').map(lambda t: len(re.findall(r'\b\w*[äöüÄÖÜß]\w*\b',t)))
    g=f[f.profile!='blank'].groupby('profile').agg(unknown_share=('unk','mean'),umlaut_words_per_page=('uml_words','mean'))
    g['version']=name; rows.append(g.reset_index())
U=pd.concat(rows); print(U.pivot(index='version',columns='profile',values='unknown_share').round(3).to_string()); print()
print(U.pivot(index='version',columns='profile',values='umlaut_words_per_page').round(2).to_string())
U.to_csv(S+'real_unknown_share.csv',index=False)
# downstream
res=[]
for name,txt in [('current OCR',{(b,p):t for b,p,t in zip(old.bundle_id,old.page_id,old.ocr_text)}),
                 ('v2 + umlaut repair',{(b,p):t for b,p,t in zip(new.bundle_id,new.page_id,new.fixed)})]:
    P1,D1=attach_text(Pd,Dd,txt)
    for C in [1,10]:
        for i,(tr,ev) in enumerate(cv_folds(P1,5,0)):
            r=evaluate(P1,D1,tr,ev,C_seg=1,C_clf=C); r.update(text=name,C_clf=C,fold=i); res.append(r)
R=pd.DataFrame(res); R.to_csv(S+'downstream_compare.csv',index=False)
cols=['boundary_precision','boundary_recall','doc_exact_match','macro_f1','accuracy','recall_medication_plan','end_to_end']
print(R.groupby(['text','C_clf'])[cols].mean().round(3).to_string())
print(R.groupby(['text','C_clf'])['macro_f1'].std().round(3).to_string())

import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
which=sys.argv[1] if len(sys.argv)>1 else 'fake_200dpi'
F=pd.read_pickle(S+'fakes.pkl').set_index('path')
R=pd.read_json(S+f'variants_{which}.jsonl',lines=True)
pages=F[F.profile==which].head(int(os.environ.get('NPAGES',40))).index
R=R[R.path.isin(pages)].drop_duplicates(['variant','path'],keep='last')
rows=[]
for _,r in R.iterrows():
    t=F.loc[r.path,'truth']
    for choice,col in [('kept (max conf)','text'),('always deu+eng','text_de'),('always eng+deu','text_ed')]:
        m=metrics(t,r[col]); m.update(variant=r.variant,choice=choice,path=r.path,conf=r.conf); rows.append(m)
M=pd.DataFrame(rows)
n=M.groupby('variant').path.nunique()
T=(M[M.choice=='kept (max conf)'].groupby('variant')[['word_recall','umlaut_recall','junk_rate','cer','conf']].mean())
T['pages']=n; T=T.sort_values('word_recall',ascending=False)
print(T.round(3).to_string())
print('\nlanguage choice (all variants pooled):'); print(M.groupby('choice')[['word_recall','umlaut_recall','junk_rate']].mean().round(3).to_string())
M.to_pickle(S+f'variant_metrics_{which}.pkl')

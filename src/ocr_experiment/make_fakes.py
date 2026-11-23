import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *; from degrade import degrade
import cv2
tl = pd.read_pickle(S + 'textlayer.pkl')
cd = tl[(tl.profile == 'clean_digital') & (tl.textlayer_words > 20)]
# sample 80 pages spread over bundles
sample = cd.sample(frac=1, random_state=0).groupby('bundle_id').head(2).sample(80, random_state=0)
out = f"{S}fakes"; os.makedirs(out, exist_ok=True); rows = []
for i, (b, p, text) in enumerate(zip(sample.bundle_id, sample.page_id, sample.layer_text)):
    a = annotation(b); idx = [x['index'] for x in a['pages'] if x['page_id'] == p][0]; pg = pdf_of(b)[idx]
    for prof, dpi in [("fake_200dpi", 200), ("fake_300dpi", 300)]:
        clean = np.asarray(render(pg, dpi)); g, par = degrade(clean, prof, seed=i * 7 + dpi)
        path = f"{out}/{b}_{p}_{prof}.png"; cv2.imwrite(path, g)
        rows.append(dict(bundle_id=b, page_id=p, profile=prof, path=path, truth=text, **par))
pd.DataFrame(rows).to_pickle(S + 'fakes.pkl'); print(len(rows), 'fake pages')

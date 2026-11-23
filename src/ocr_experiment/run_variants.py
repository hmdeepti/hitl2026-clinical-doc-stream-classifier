import sys, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *; import common
from preprocess import to_pipeline_300, apply
import cv2
from concurrent.futures import ProcessPoolExecutor
BEST = __import__("os").environ.get("TESSDATA_BEST", "tessdata_best")  # folder with the tesseract "best" models
VARIANTS = {   # name: (cleanup recipe, model set)
    "V0 current pipeline": ([], "std"),
    "V1 + median filter": (["median"], "std"),
    "V2 + despeckle": (["despeckle"], "std"),
    "V3 + remove lines": (["lines"], "std"),
    "V4 + deskew": (["deskew"], "std"),
    "V5 + contrast stretch": (["contrast"], "std"),
    "V6 + Otsu binarize": (["otsu"], "std"),
    "V7 + Sauvola binarize": (["sauvola"], "std"),
    "V8 + upscale 1.5x": (["upscale"], "std"),
    "V9 best models only": ([], "best"),
}
def job(args):
    name, recipe, models, path, profile = args
    g = cv2.imread(path, 0); dpi = 200 if "200" in profile else 300
    g = apply(to_pipeline_300(g, dpi), recipe)
    common.TESS = BEST if models.startswith("best") else f"{PROJ}/resources/tessdata"
    langs = ("deu", "deu+eng") if models.endswith("_deu") else ("eng+deu", "deu+eng")
    r = {l: tess(Image.fromarray(g), l) for l in langs}
    if "eng+deu" not in r: r["eng+deu"] = r["deu"]
    if "deu" not in r: r["deu"] = r["deu+eng"]
    best = max(langs, key=lambda l: r[l][1])
    return {"variant": name, "path": path, "text": r[best][0], "conf": r[best][1], "lang": best,
            "text_ed": r["eng+deu"][0], "conf_ed": r["eng+deu"][1], "text_de": r["deu+eng"][0], "conf_de": r["deu+eng"][1],
            "text_deu": r["deu"][0], "conf_deu": r["deu"][1]}
if __name__ == "__main__":
    which = sys.argv[1]; out = f"{S}variants_{which}.jsonl"
    F = pd.read_pickle(S + "fakes.pkl"); F = F[F.profile == which].head(int(os.environ.get("NPAGES", 40)))
    variants = json.loads(sys.argv[2]) if len(sys.argv) > 2 else VARIANTS
    done = set()
    if os.path.exists(out):
        for l in open(out): d = json.loads(l); done.add((d["variant"], d["path"]))
    todo = [(n, rec, m, p, pr) for n, (rec, m) in variants.items() for p, pr in zip(F.path, F.profile)
            if pr == which and (n, p) not in done]
    print(len(todo), "jobs", flush=True); t0 = time.time()
    with ProcessPoolExecutor(2) as ex, open(out, "a") as f:
        for i, res in enumerate(ex.map(job, todo, chunksize=1), 1):
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush()
            if i % 20 == 0: print(i, round(time.time() - t0), "s", flush=True)
    print("done", round(time.time() - t0), flush=True)

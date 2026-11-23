"""Usage: from umlaut_repair import fix_text  (scripts/ on sys.path).
Dictionary-checked umlaut restoration for OCR output. Only changes a word if
(1) the OCR word is in no dictionary and (2) exactly the umlaut-restored form is a German (medical) word."""
import re, itertools
from functools import lru_cache
from pathlib import Path
from spylls.hunspell import Dictionary
DICT = str(Path(__file__).resolve().parents[1] / "resources" / "dictionaries")
de = Dictionary.from_files(f"{DICT}/de_DE_frami"); en = Dictionary.from_files(f"{DICT}/en_US")
med = {l.strip().lower() for f in ["medicalterms_de.txt", "icd-10-de.txt"] for l in Path(f"{DICT}/{f}").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
SUBS = [("ii", "ü"), ("u", "ü"), ("a", "ä"), ("o", "ö"), ("R", "ß"), ("B", "ß"), ("ss", "ß"), ("A", "Ä"), ("U", "Ü"), ("O", "Ö"), ("fi", "ü"), ("ti", "ü")]
def known(w):
    return w.lower() in med or any(d.lookup(v) for d in (de, en) for v in {w, w.lower(), w.capitalize()})
def known_de(w):
    return w.lower() in med or any(de.lookup(v) for v in {w, w.lower(), w.capitalize()})
@lru_cache(maxsize=None)
def fix_word(w):
    if len(w) < 3 or known(w) or re.search("[äöüßÄÖÜ]", w): return w
    spots = [(m.start(), a, b) for a, b in SUBS for m in re.finditer(re.escape(a), w)]
    cands = set()
    for k in (1, 2):
        for combo in itertools.combinations(spots, k):
            pos = [c[0] for c in combo]
            if len(set(pos)) < k: continue
            s = w
            for p, a, b in sorted(combo, reverse=True):
                if s[p:p + len(a)] != a: break
                s = s[:p] + b + s[p + len(a):]
            else:
                if known_de(s): cands.add(s)
        if cands: break
    return cands.pop() if len(cands) == 1 else w
def fix_text(t):
    return re.sub(r"[A-Za-zÄÖÜäöüß]{3,}", lambda m: fix_word(m.group(0)), t or "")

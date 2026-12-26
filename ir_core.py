import math, re
from collections import Counter
import numpy as np
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-small"
STOP = set(StopWordRemoverFactory().get_stop_words())
STEMMER = StemmerFactory().create_stemmer()
_cache = {}

def stem(w):
    if w not in _cache:
        _cache[w] = STEMMER.stem(w)
    return _cache[w]

def preprocess(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP]

def load_data(path="dataset_crawling_ir.csv"):
    df = pd.read_csv(path).dropna(subset=["doc_id", "title", "content"])
    df = df[df.content.str.strip() != ""]
    return df.drop_duplicates("doc_id").drop_duplicates("url").drop_duplicates("content").reset_index(drop=True)

def chunks(text, size=180, overlap=30):
    w = str(text).split()
    return [" ".join(w[i:i + size]) for i in range(0, max(len(w) - overlap, 1), size - overlap)]

class SearchEngine:
    def __init__(self, df, k1=1.2, b=0.75):
        self.df, self.k1, self.b = df, k1, b
        # BM25 (klasik)
        docs = [preprocess(f"{t} {c}") for t, c in zip(df.title, df.content)]
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs])
        dfreq = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in dfreq.items()}
        # Embedding per potongan agar dokumen panjang tidak terpotong
        self.model = SentenceTransformer(MODEL)
        texts, owner, self.chunk_text = [], [], []
        for i, (t, c) in enumerate(zip(df.title, df.content)):
            for ch in chunks(c):
                texts.append(f"passage: {t}. {ch}")
                self.chunk_text.append(ch)
                owner.append(i)
        self.owner = np.array(owner)
        self.emb = self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)

    def bm25(self, query):
        s = np.zeros(len(self.df))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.len.mean())
        for t in preprocess(query):
            if t in self.idf:
                f = np.array([c[t] for c in self.tf])
                s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s

    def semantic(self, query):
        q = self.model.encode(f"query: {query}", normalize_embeddings=True)
        sim = self.emb @ q  # vektor ternormalisasi: dot product = cosine
        s, best = np.full(len(self.df), -1.0), [""] * len(self.df)
        for j, i in enumerate(self.owner):
            if sim[j] > s[i]:
                s[i], best[i] = sim[j], self.chunk_text[j]
        return s, best

    def rank(self, query, method):
        """Kembalikan (urutan indeks dokumen, skor, potongan teks)."""
        sem, best = self.semantic(query)
        lex = self.bm25(query)
        order = lambda s: np.argsort(-s, kind="stable")
        if method == "Semantic":
            return order(sem), sem, best
        lex_order = [i for i in order(lex) if lex[i] > 0]
        if method == "BM25":
            return np.array(lex_order, dtype=int), lex, best
        rrf = np.zeros(len(self.df))
        for ranking in (lex_order, order(sem)):
            for r, i in enumerate(ranking, 1):
                rrf[i] += 1 / (60 + r)
        return order(rrf), rrf, best

    def search(self, query, method="Semantic", k=5):
        idx, score, best = self.rank(query, method)
        return pd.DataFrame([{"rank": r, "doc_id": self.df.doc_id[i], "title": self.df.title[i],
                              "score": round(float(score[i]), 4), "url": self.df.url[i],
                              "snippet": best[i][:300]} for r, i in enumerate(idx[:k], 1)])
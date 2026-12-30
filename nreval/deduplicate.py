"""Character 2--4-gram TF-IDF and optional supplied semantic embeddings."""

from __future__ import annotations
import math, re, unicodedata
from collections import Counter, defaultdict
from .data import write_json, read_json


def text_of(q):
    return q["question"] + "\n" + "\n".join(q.get("options", {}).values())


def grams(text):
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()
    return Counter(text[i : i + n] for n in [2, 3, 4] for i in range(max(0, len(text) - n + 1)))


def tfidf_vectors(items):
    counts = [grams(text_of(q)) for q in items]
    df = Counter()
    for count in counts:
        df.update(count.keys())
    n = len(items)
    result = []
    for count in counts:
        vector = {
            g: (1 + math.log(freq)) * (math.log((n + 1) / (df[g] + 1)) + 1)
            for g, freq in count.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1
        result.append({g: v / norm for g, v in vector.items()})
    return result


def find_duplicates(
    items, output, threshold=0.85, against=None, embeddings=None, semantic_threshold=0.9
):
    if len({q["id"] for q in items}) != len(items):
        raise ValueError("题目ID重复")
    if against is not None and set(q["id"] for q in items) & set(q["id"] for q in against):
        raise ValueError("外部题库ID与正式题库重合，请给外部题加独立前缀")
    combined = list(items) + list(against or [])
    vectors = tfidf_vectors(combined)
    postings = defaultdict(dict)
    pairs = []
    parents = {q["id"]: q["id"] for q in items}

    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def union(a, b):
        parents[find(a)] = find(b)

    for i, (q, vector) in enumerate(zip(combined, vectors)):
        sums = defaultdict(float)
        for term, weight in vector.items():
            for j, other in postings.get(term, {}).items():
                sums[j] += weight * other
        for j, similarity in sums.items():
            # Against mode compares published candidates to the external source only.
            if against is not None and ((i < len(items)) == (j < len(items))):
                continue
            if similarity > threshold:
                a, b = combined[j]["id"], q["id"]
                pairs.append(
                    {
                        "a": a,
                        "b": b,
                        "similarity": round(similarity, 8),
                        "method": "character_2_4gram_tfidf",
                    }
                )
                if i < len(items) and j < len(items):
                    union(a, b)
        for term, weight in vector.items():
            postings[term][i] = weight
    if embeddings is not None:
        import numpy as np

        e = read_json(embeddings)
        ids = [q["id"] for q in items if q["id"] in e]
        matrix = np.asarray([e[qid] for qid in ids], dtype=float)
        if len(ids) != len(items) or matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError("语义向量须覆盖所有题目，且维度一致、数值有限")
        norms = np.linalg.norm(matrix, axis=1)
        if (norms == 0).any():
            raise ValueError("语义向量不能为零向量")
        matrix = matrix / norms[:, None]
        for i in range(len(ids)):
            scores = matrix[:i] @ matrix[i]
            for j in np.flatnonzero(scores > semantic_threshold):
                pairs.append(
                    {
                        "a": ids[int(j)],
                        "b": ids[i],
                        "similarity": float(scores[j]),
                        "method": "supplied_semantic_embedding",
                    }
                )
                union(ids[int(j)], ids[i])
    clusters = defaultdict(list)
    for qid in parents:
        clusters[find(qid)].append(qid)
    result = {
        "threshold": threshold,
        "ngram_range": [2, 4],
        "sublinear_tf": True,
        "pairs": pairs,
        "clusters": [ids for ids in clusters.values() if len(ids) > 1],
    }
    write_json(output, result)
    return result

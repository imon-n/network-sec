
"""
Evidence retrieval (#12).

Retrieves evidence from:
- Device records
- MUD profiles
- Past incidents

Backends:
1. sentence-transformers
2. TF-IDF
3. Empty backend when no usable documents exist

Works offline with TF-IDF.
"""

import numpy as np


class Retriever:

    def __init__(
        self,
        docs,
        backend="auto",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    ):

        # ----------------------------------------------------
        # PREPARE DOCUMENTS
        # ----------------------------------------------------

        self.docs = []

        for doc in docs:

            if not isinstance(doc, dict):
                continue

            text = str(doc.get("text", "")).strip()

            if not text:
                continue

            self.docs.append({
                **doc,
                "text": text,
            })

        self.backend = "empty"
        self.M = None
        self.model = None
        self.vec = None

        # No documents: do not train a vectorizer.
        if not self.docs:
            print(
                "RAG: no documents available; "
                "retrieval will return empty results."
            )
            return

        texts = [
            doc["text"]
            for doc in self.docs
        ]

        # ----------------------------------------------------
        # SENTENCE TRANSFORMER
        # ----------------------------------------------------

        if backend in ("auto", "sbert"):

            try:

                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(model_name)

                self.M = self.model.encode(
                    texts,
                    normalize_embeddings=True,
                )

                self.backend = "sbert"

                print(
                    f"RAG: Sentence Transformer loaded "
                    f"({len(self.docs)} documents)."
                )

                return

            except Exception as exc:

                if backend == "sbert":
                    raise RuntimeError(
                        f"Sentence Transformer initialization failed: {exc}"
                    ) from exc

                print(
                    "RAG: Sentence Transformer unavailable; "
                    "falling back to TF-IDF."
                )

        # ----------------------------------------------------
        # TF-IDF
        # ----------------------------------------------------

        if backend not in ("auto", "sbert", "tfidf"):
            raise ValueError(
                f"Unsupported retrieval backend: {backend}"
            )

        from sklearn.feature_extraction.text import TfidfVectorizer

        # First try word-based TF-IDF.
        try:

            self.vec = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
            )

            self.M = self.vec.fit_transform(texts)

            self.backend = "tfidf"

        except ValueError:

            # Fallback: character-based TF-IDF.
            # Useful when documents contain unusual tokens.
            try:

                self.vec = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                )

                self.M = self.vec.fit_transform(texts)

                self.backend = "tfidf"

                print(
                    "RAG: using character-based TF-IDF fallback."
                )

            except ValueError:

                # No usable vocabulary even after fallback.
                self.vec = None
                self.M = None
                self.backend = "empty"

                print(
                    "RAG: documents contain no usable text; "
                    "retrieval disabled."
                )

        if self.backend == "tfidf":

            print(
                f"RAG: TF-IDF trained "
                f"({len(self.docs)} documents)."
            )

    # ========================================================
    # SEARCH
    # ========================================================

    def search(self, query, k=4, kind=None):

        if not self.docs:
            return []

        if self.backend == "empty":
            return []

        query = str(query).strip()

        if not query:
            return []

        if k <= 0:
            return []

        # ----------------------------------------------------
        # SBERT SIMILARITY
        # ----------------------------------------------------

        if self.backend == "sbert":

            query_vector = self.model.encode(
                [query],
                normalize_embeddings=True,
            )[0]

            sims = self.M @ query_vector

        # ----------------------------------------------------
        # TF-IDF SIMILARITY
        # ----------------------------------------------------

        else:

            query_vector = self.vec.transform([query])

            sims = (
                self.M @ query_vector.T
            ).toarray().ravel()

        # ----------------------------------------------------
        # RANK RESULTS
        # ----------------------------------------------------

        order = np.argsort(-sims)

        results = []

        for i in order:

            doc = self.docs[i]

            if kind and doc.get("kind") != kind:
                continue

            results.append({
                **doc,
                "score": float(sims[i]),
            })

            if len(results) >= k:
                break

        return results

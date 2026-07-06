"""
retriever.py
------------
Lightweight retrieval over the past-email dataset, used to ground the LLM's
suggested reply (RAG-style). Uses TF-IDF + cosine similarity (scikit-learn)
rather than a hosted embedding API, so retrieval works fully offline with
no API key and no external network call. This is a deliberate trade-off:
    + Zero cost, zero dependency on network/API availability, fully
      deterministic and easy to unit-test.
    - Purely lexical: misses paraphrases/synonyms an embedding model would
      catch (e.g. "cancel" vs "close my account").
For this dataset's vocabulary (support emails, moderate size, fairly
templated language) TF-IDF retrieval performs adequately; see README for
the discussion of upgrading to embeddings for a production system.
"""
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class EmailRetriever:
    def __init__(self, dataset_path=None, exclude_ids=None):
        if dataset_path is None:
            dataset_path = os.path.join(os.path.dirname(__file__), "..", "data", "dataset.json")
        with open(dataset_path) as f:
            full_dataset = json.load(f)
        exclude_ids = set(exclude_ids or [])
        # Exclude held-out test examples from the retrieval corpus so a test
        # email can never retrieve itself (or be used as its own few-shot
        # example) -- see README section on train/test split.
        self.dataset = [d for d in full_dataset if d["id"] not in exclude_ids]
        self.corpus = [d["subject"] + " " + d["incoming_email"] for d in self.dataset]
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.matrix = self.vectorizer.fit_transform(self.corpus)

    def retrieve(self, incoming_email, subject="", k=3):
        query = subject + " " + incoming_email
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = sims.argsort()[::-1][:k]
        return [
            {"score": float(sims[i]), **self.dataset[i]}
            for i in top_idx
        ]

    def predict_category(self, incoming_email, subject="", k=5):
        """Majority-vote category among top-k retrieved examples (used for
        picking the right company-policy snippet even before the LLM sees
        the email)."""
        top = self.retrieve(incoming_email, subject, k=k)
        from collections import Counter
        cats = Counter(t["category"] for t in top)
        return cats.most_common(1)[0][0], top

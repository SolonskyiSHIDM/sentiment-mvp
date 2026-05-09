from dataclasses import dataclass
from typing import Callable, Dict, List

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    vectorizer_kwargs: Dict
    clf_factory: Callable[[], object]


def build_pipeline(spec: ModelSpec) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(**spec.vectorizer_kwargs)),
        ("clf", spec.clf_factory()),
    ])


SPECS: List[ModelSpec] = [
    ModelSpec(
        name="char_svm",
        description="Char TF-IDF (3-5) + LinearSVC",
        vectorizer_kwargs={"analyzer": "char", "ngram_range": (3, 5), "min_df": 2},
        clf_factory=lambda: LinearSVC(class_weight="balanced"),
    ),
    ModelSpec(
        name="word_logreg",
        description="Word TF-IDF (1-2) + LogisticRegression",
        vectorizer_kwargs={"analyzer": "word", "ngram_range": (1, 2), "min_df": 2},
        clf_factory=lambda: LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear"
        ),
    ),
    ModelSpec(
        name="char_logreg",
        description="Char TF-IDF (3-5) + LogisticRegression",
        vectorizer_kwargs={"analyzer": "char", "ngram_range": (3, 5), "min_df": 2},
        clf_factory=lambda: LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear"
        ),
    ),
]
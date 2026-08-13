# Faithful Python export of notebooks/generative_shift_medical_abstracts.ipynb
# The notebook remains the authoritative implementation.

# %% [notebook cell 1]
# ============================================================
# CELL 1: IMPORTS AND SETUP
# ============================================================

import os
import re
import json
import math
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from scipy.stats import chi2_contingency, ttest_rel
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "DWM_abstracts_medi.csv"

OUTPUT_DIR = PROJECT_ROOT / "results"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

OUTPUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
TABLE_DIR.mkdir(exist_ok=True)

print("Setup complete.")
print("Output directory:", OUTPUT_DIR.resolve())

# %% [notebook cell 2]
# ============================================================
# CELL 2: LOAD DATASET AND DETECT COLUMNS
# ============================================================

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

def find_column(columns, possible_keywords):
    for col in columns:
        col_lower = col.lower().strip()
        for keywords in possible_keywords:
            if all(k.lower() in col_lower for k in keywords):
                return col
    return None

title_col = find_column(df.columns, [["title"]])

human_col = find_column(
    df.columns,
    [
        ["human", "abstract"],
        ["human"],
        ["original", "abstract"],
        ["abstract"]
    ]
)

ai_col = find_column(
    df.columns,
    [
        ["ai", "abstract"],
        ["generated", "abstract"],
        ["ai"],
        ["generated"]
    ]
)

print("\nDetected columns:")
print("Title:", title_col)
print("Human abstract:", human_col)
print("AI-combined abstract:", ai_col)

# Manual fallback if needed
# title_col = "title"
# human_col = "human abstract"
# ai_col = "AI-generated abstract"

if title_col is None or human_col is None or ai_col is None:
    raise ValueError("Column detection failed. Manually set title_col, human_col, and ai_col.")

# %% [notebook cell 3]
# ============================================================
# CELL 3: CLEAN TEXT AND BUILD DATASET
# ============================================================

work_df = df[[title_col, human_col, ai_col]].copy()
work_df.columns = ["title", "human_abstract", "ai_combined_abstract"]

work_df = work_df.dropna(subset=["title", "human_abstract", "ai_combined_abstract"])
work_df = work_df.drop_duplicates()
work_df = work_df.reset_index(drop=True)

def clean_text(text):
    text = str(text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip().lower()
    return text

def count_words(text):
    return len(str(text).split())

def truncate_to_n_words(text, n):
    words = str(text).split()
    return " ".join(words[:max(int(n), 1)])

work_df["paper_id"] = range(1, len(work_df) + 1)

work_df["title_clean"] = work_df["title"].apply(clean_text)
work_df["human_clean"] = work_df["human_abstract"].apply(clean_text)
work_df["ai_clean"] = work_df["ai_combined_abstract"].apply(clean_text)

work_df["title_word_count"] = work_df["title_clean"].apply(count_words)
work_df["human_word_count"] = work_df["human_clean"].apply(count_words)
work_df["ai_word_count"] = work_df["ai_clean"].apply(count_words)

# Length-controlled AI version
work_df["ai_length_controlled_clean"] = work_df.apply(
    lambda row: truncate_to_n_words(row["ai_clean"], row["human_word_count"]),
    axis=1
)
work_df["ai_length_controlled_word_count"] = work_df["ai_length_controlled_clean"].apply(count_words)

# Long format for original analysis
human_long = work_df[["paper_id", "title_clean", "human_clean"]].copy()
human_long.columns = ["paper_id", "title", "text"]
human_long["corpus_type"] = "human"

ai_long = work_df[["paper_id", "title_clean", "ai_clean"]].copy()
ai_long.columns = ["paper_id", "title", "text"]
ai_long["corpus_type"] = "ai_combined"

long_df = pd.concat([human_long, ai_long], ignore_index=True)
long_df = long_df[["paper_id", "corpus_type", "title", "text"]]

# Long format for length-controlled analysis
ai_lc_long = work_df[["paper_id", "title_clean", "ai_length_controlled_clean"]].copy()
ai_lc_long.columns = ["paper_id", "title", "text"]
ai_lc_long["corpus_type"] = "ai_length_controlled"

long_lc_df = pd.concat([human_long, ai_lc_long], ignore_index=True)
long_lc_df = long_lc_df[["paper_id", "corpus_type", "title", "text"]]

work_df.to_csv(TABLE_DIR / "clean_paired_dataset.csv", index=False)
long_df.to_csv(TABLE_DIR / "long_format_original_ai.csv", index=False)
long_lc_df.to_csv(TABLE_DIR / "long_format_length_controlled_ai.csv", index=False)

print("Clean paired records:", len(work_df))
print("Original long-format documents:", len(long_df))
print("Length-controlled long-format documents:", len(long_lc_df))

display(work_df.head())

# %% [notebook cell 4]
# ============================================================
# CELL 4: DATASET STATISTICS
# ============================================================

def vocab_size(texts):
    vocab = set()
    for text in texts:
        vocab.update(str(text).split())
    return len(vocab)

stats_df = pd.DataFrame({
    "Statistic": [
        "Number of documents",
        "Mean word count",
        "Median word count",
        "Minimum word count",
        "Maximum word count",
        "Vocabulary size"
    ],
    "Human Abstract": [
        len(work_df),
        work_df["human_word_count"].mean(),
        work_df["human_word_count"].median(),
        work_df["human_word_count"].min(),
        work_df["human_word_count"].max(),
        vocab_size(work_df["human_clean"])
    ],
    "AI-Combined Abstract": [
        len(work_df),
        work_df["ai_word_count"].mean(),
        work_df["ai_word_count"].median(),
        work_df["ai_word_count"].min(),
        work_df["ai_word_count"].max(),
        vocab_size(work_df["ai_clean"])
    ],
    "AI-Length-Controlled Abstract": [
        len(work_df),
        work_df["ai_length_controlled_word_count"].mean(),
        work_df["ai_length_controlled_word_count"].median(),
        work_df["ai_length_controlled_word_count"].min(),
        work_df["ai_length_controlled_word_count"].max(),
        vocab_size(work_df["ai_length_controlled_clean"])
    ]
})

stats_df.to_csv(TABLE_DIR / "dataset_statistics.csv", index=False)

display(stats_df)

plt.figure(figsize=(9, 5))
plt.hist(work_df["human_word_count"], bins=40, alpha=0.6, label="Human")
plt.hist(work_df["ai_word_count"], bins=40, alpha=0.6, label="AI-Combined")
plt.hist(work_df["ai_length_controlled_word_count"], bins=40, alpha=0.6, label="AI-Length-Controlled")
plt.xlabel("Word Count")
plt.ylabel("Number of Documents")
plt.title("Word Count Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "word_count_distribution.png", dpi=300)
plt.show()

# %% [notebook cell 5]
# ============================================================
# CELL 5: TF-IDF VECTORIZATION FUNCTION
# ============================================================

def build_tfidf(long_data, min_df=5, max_df=0.80):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
        norm="l2"
    )

    texts = long_data["text"].fillna("").astype(str).tolist()
    X = vectorizer.fit_transform(texts)
    features = np.array(vectorizer.get_feature_names_out())

    return vectorizer, X, features

tfidf_vectorizer, X_tfidf, feature_names = build_tfidf(long_df)
tfidf_lc_vectorizer, X_tfidf_lc, feature_names_lc = build_tfidf(long_lc_df)

print("Original TF-IDF shape:", X_tfidf.shape)
print("Length-controlled TF-IDF shape:", X_tfidf_lc.shape)

settings = {
    "lowercase": True,
    "stop_words": "english",
    "ngram_range": [1, 2],
    "min_df": 5,
    "max_df": 0.80,
    "sublinear_tf": True,
    "norm": "l2",
    "original_shape": list(X_tfidf.shape),
    "length_controlled_shape": list(X_tfidf_lc.shape)
}

with open(OUTPUT_DIR / "tfidf_settings.json", "w") as f:
    json.dump(settings, f, indent=4)

# %% [notebook cell 6]
# ============================================================
# CELL 6: CONTRASTIVE TF-IDF TERMS
# ============================================================

def contrastive_tfidf(long_data, X, features, ai_label):
    labels = long_data["corpus_type"].values

    ai_mask = labels == ai_label
    human_mask = labels == "human"

    X_ai = X[ai_mask]
    X_human = X[human_mask]

    mean_ai = np.asarray(X_ai.mean(axis=0)).ravel()
    mean_human = np.asarray(X_human.mean(axis=0)).ravel()

    diff = mean_ai - mean_human

    out = pd.DataFrame({
        "term": features,
        "mean_tfidf_ai": mean_ai,
        "mean_tfidf_human": mean_human,
        "tfidf_difference_ai_minus_human": diff
    })

    return out.sort_values("tfidf_difference_ai_minus_human", ascending=False)

contrastive_original = contrastive_tfidf(
    long_df,
    X_tfidf,
    feature_names,
    ai_label="ai_combined"
)

contrastive_lc = contrastive_tfidf(
    long_lc_df,
    X_tfidf_lc,
    feature_names_lc,
    ai_label="ai_length_controlled"
)

contrastive_original.to_csv(TABLE_DIR / "contrastive_tfidf_original_ai.csv", index=False)
contrastive_lc.to_csv(TABLE_DIR / "contrastive_tfidf_length_controlled_ai.csv", index=False)

top_ai_original = contrastive_original.head(50)
top_human_original = contrastive_original.tail(50).sort_values("tfidf_difference_ai_minus_human")

top_ai_lc = contrastive_lc.head(50)
top_human_lc = contrastive_lc.tail(50).sort_values("tfidf_difference_ai_minus_human")

top_ai_original.to_csv(TABLE_DIR / "top_ai_terms_original.csv", index=False)
top_human_original.to_csv(TABLE_DIR / "top_human_terms_original.csv", index=False)
top_ai_lc.to_csv(TABLE_DIR / "top_ai_terms_length_controlled.csv", index=False)
top_human_lc.to_csv(TABLE_DIR / "top_human_terms_length_controlled.csv", index=False)

print("Top AI-combined distinctive terms:")
display(top_ai_original.head(20))

print("Top Human distinctive terms:")
display(top_human_original.head(20))

# %% [notebook cell 7]
# ============================================================
# CELL 7: CONTRASTIVE TERM PLOTS
# ============================================================

def plot_contrastive_terms(contrastive_df, out_path, title, n=15):
    top_ai = contrastive_df.head(n)
    top_human = contrastive_df.tail(n).sort_values("tfidf_difference_ai_minus_human")

    plot_df = pd.concat([top_human, top_ai])

    plt.figure(figsize=(10, 8))
    plt.barh(
        plot_df["term"],
        plot_df["tfidf_difference_ai_minus_human"]
    )
    plt.axvline(0, linestyle="--")
    plt.xlabel("Mean TF-IDF Difference: AI - Human")
    plt.ylabel("Term")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.show()

plot_contrastive_terms(
    contrastive_original,
    FIG_DIR / "contrastive_terms_original_ai.png",
    "Top Contrastive Terms: AI-Combined vs Human"
)

plot_contrastive_terms(
    contrastive_lc,
    FIG_DIR / "contrastive_terms_length_controlled_ai.png",
    "Top Contrastive Terms: Length-Controlled AI vs Human"
)

# %% [notebook cell 8]
# ============================================================
# CELL 8: PYTHON KEYNESS AND LOG-RATIO ANALYSIS
# ============================================================

def tokenize_for_counts(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\- ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if len(t) >= 3]
    return tokens

def keyness_log_ratio(ai_texts, human_texts, min_total_count=5):
    ai_counter = Counter()
    human_counter = Counter()

    for text in ai_texts:
        ai_counter.update(tokenize_for_counts(text))

    for text in human_texts:
        human_counter.update(tokenize_for_counts(text))

    vocab = sorted(set(ai_counter.keys()) | set(human_counter.keys()))

    total_ai = sum(ai_counter.values())
    total_human = sum(human_counter.values())

    rows = []

    for term in vocab:
        ai_count = ai_counter[term]
        human_count = human_counter[term]
        total_count = ai_count + human_count

        if total_count < min_total_count:
            continue

        # 2x2 table
        table = np.array([
            [ai_count, total_ai - ai_count],
            [human_count, total_human - human_count]
        ])

        try:
            chi2, p_value, _, _ = chi2_contingency(table, correction=False)
        except Exception:
            chi2, p_value = np.nan, np.nan

        # Smoothed log-ratio
        log_ratio = math.log2(
            ((ai_count + 0.5) / (total_ai + 1)) /
            ((human_count + 0.5) / (total_human + 1))
        )

        rows.append({
            "term": term,
            "ai_count": ai_count,
            "human_count": human_count,
            "total_count": total_count,
            "chi2": chi2,
            "p_value": p_value,
            "log_ratio_ai_vs_human": log_ratio
        })

    out = pd.DataFrame(rows)
    out = out.sort_values("log_ratio_ai_vs_human", ascending=False)
    return out

keyness_original = keyness_log_ratio(
    work_df["ai_clean"],
    work_df["human_clean"],
    min_total_count=5
)

keyness_lc = keyness_log_ratio(
    work_df["ai_length_controlled_clean"],
    work_df["human_clean"],
    min_total_count=5
)

keyness_original.to_csv(TABLE_DIR / "python_keyness_logratio_original_ai.csv", index=False)
keyness_lc.to_csv(TABLE_DIR / "python_keyness_logratio_length_controlled_ai.csv", index=False)

print("Top AI log-ratio terms:")
display(keyness_original.head(20))

print("Top Human log-ratio terms:")
display(keyness_original.tail(20).sort_values("log_ratio_ai_vs_human"))

# %% [notebook cell 9]
# ============================================================
# CELL 9: NMF TOPIC MODELING
# ============================================================

def run_nmf_topics(X, features, long_data, n_topics=10, n_top_words=12, label_name="original"):
    nmf = NMF(
        n_components=n_topics,
        random_state=RANDOM_STATE,
        init="nndsvda",
        max_iter=800
    )

    W = nmf.fit_transform(X)
    H = nmf.components_

    topic_rows = []

    for topic_id, weights in enumerate(H):
        top_idx = weights.argsort()[::-1][:n_top_words]
        top_terms = features[top_idx]
        top_weights = weights[top_idx]

        topic_rows.append({
            "topic_id": topic_id,
            "top_terms": ", ".join(top_terms),
            "top_weights": ", ".join([f"{w:.4f}" for w in top_weights])
        })

    topic_df = pd.DataFrame(topic_rows)

    assigned_topics = W.argmax(axis=1)
    topic_strength = W.max(axis=1)

    out_long = long_data.copy()
    out_long[f"nmf_topic_k{n_topics}"] = assigned_topics
    out_long[f"nmf_topic_strength_k{n_topics}"] = topic_strength

    topic_col = f"nmf_topic_k{n_topics}"

    prev = (
        out_long
        .groupby([topic_col, "corpus_type"])
        .size()
        .reset_index(name="count")
    )

    prev["proportion"] = prev.groupby("corpus_type")["count"].transform(lambda x: x / x.sum())

    pivot = prev.pivot(index=topic_col, columns="corpus_type", values="proportion").fillna(0)

    ai_cols = [c for c in pivot.columns if c != "human"]
    ai_col = ai_cols[0]

    pivot["shift_ai_minus_human"] = pivot[ai_col] - pivot["human"]
    pivot["top_terms"] = pivot.index.map(dict(zip(topic_df["topic_id"], topic_df["top_terms"])))
    pivot = pivot.reset_index()

    topic_df.to_csv(TABLE_DIR / f"nmf_topics_{label_name}_k{n_topics}.csv", index=False)
    pivot.to_csv(TABLE_DIR / f"nmf_topic_prevalence_shift_{label_name}_k{n_topics}.csv", index=False)
    out_long.to_csv(TABLE_DIR / f"long_with_nmf_topics_{label_name}_k{n_topics}.csv", index=False)

    return nmf, W, H, topic_df, pivot, out_long

nmf_original, W_original, H_original, topics_original, topic_shift_original, long_topics_original = run_nmf_topics(
    X_tfidf,
    feature_names,
    long_df,
    n_topics=10,
    label_name="original_ai"
)

nmf_lc, W_lc, H_lc, topics_lc, topic_shift_lc, long_topics_lc = run_nmf_topics(
    X_tfidf_lc,
    feature_names_lc,
    long_lc_df,
    n_topics=10,
    label_name="length_controlled_ai"
)

print("Original AI NMF topics:")
display(topics_original)

print("Original AI topic prevalence shift:")
display(topic_shift_original.sort_values("shift_ai_minus_human", ascending=False))

# %% [notebook cell 10]
# ============================================================
# CELL 10: TOPIC SHIFT HEATMAP
# ============================================================

def plot_topic_shift_heatmap(topic_shift_df, out_path, title):
    cols = [c for c in topic_shift_df.columns if c not in ["top_terms"]]
    corpus_cols = [c for c in cols if c not in ["nmf_topic_k10", "shift_ai_minus_human"]]

    heat_data = topic_shift_df[corpus_cols + ["shift_ai_minus_human"]].values

    plt.figure(figsize=(8, 6))
    plt.imshow(heat_data, aspect="auto")
    plt.colorbar(label="Proportion / Shift")
    plt.yticks(
        range(len(topic_shift_df)),
        [f"Topic {int(i)}" for i in topic_shift_df["nmf_topic_k10"]]
    )
    plt.xticks(
        range(len(corpus_cols) + 1),
        corpus_cols + ["AI-Human Shift"],
        rotation=30,
        ha="right"
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.show()

plot_topic_shift_heatmap(
    topic_shift_original,
    FIG_DIR / "nmf_topic_shift_heatmap_original_ai.png",
    "NMF Topic Prevalence Shift: AI-Combined vs Human"
)

plot_topic_shift_heatmap(
    topic_shift_lc,
    FIG_DIR / "nmf_topic_shift_heatmap_length_controlled_ai.png",
    "NMF Topic Prevalence Shift: Length-Controlled AI vs Human"
)

# %% [notebook cell 11]
# ============================================================
# CELL 11: KMEANS DOCUMENT CLUSTERING
# ============================================================

def run_document_clustering(X, long_data, label_name="original"):
    # Reduce dimension for stable clustering metrics
    n_components = min(100, X.shape[1] - 1)

    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    X_reduced = svd.fit_transform(X)

    rows = []
    cluster_outputs = {}

    for k in [5, 10, 15]:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = km.fit_predict(X_reduced)

        sil = silhouette_score(X_reduced, labels)
        db = davies_bouldin_score(X_reduced, labels)
        ch = calinski_harabasz_score(X_reduced, labels)

        rows.append({
            "k": k,
            "silhouette_score": sil,
            "davies_bouldin_score": db,
            "calinski_harabasz_score": ch
        })

        temp = long_data.copy()
        temp[f"kmeans_cluster_k{k}"] = labels

        distribution = (
            temp.groupby([f"kmeans_cluster_k{k}", "corpus_type"])
            .size()
            .reset_index(name="count")
        )

        pivot = distribution.pivot(
            index=f"kmeans_cluster_k{k}",
            columns="corpus_type",
            values="count"
        ).fillna(0)

        pivot["total"] = pivot.sum(axis=1)

        for col in pivot.columns:
            if col != "total":
                pivot[f"{col}_percentage"] = pivot[col] / pivot["total"] * 100

        pivot = pivot.reset_index()

        pivot.to_csv(TABLE_DIR / f"kmeans_cluster_distribution_{label_name}_k{k}.csv", index=False)
        temp.to_csv(TABLE_DIR / f"long_with_kmeans_{label_name}_k{k}.csv", index=False)

        cluster_outputs[k] = {
            "model": km,
            "labels": labels,
            "distribution": pivot,
            "X_reduced": X_reduced
        }

    metrics = pd.DataFrame(rows)
    metrics.to_csv(TABLE_DIR / f"kmeans_document_clustering_metrics_{label_name}.csv", index=False)

    return metrics, cluster_outputs, X_reduced

kmeans_metrics_original, kmeans_outputs_original, X_doc_reduced_original = run_document_clustering(
    X_tfidf,
    long_df,
    label_name="original_ai"
)

kmeans_metrics_lc, kmeans_outputs_lc, X_doc_reduced_lc = run_document_clustering(
    X_tfidf_lc,
    long_lc_df,
    label_name="length_controlled_ai"
)

print("Original AI KMeans metrics:")
display(kmeans_metrics_original)

print("Length-controlled AI KMeans metrics:")
display(kmeans_metrics_lc)

# %% [notebook cell 12]
# ============================================================
# CELL 12: DOCUMENT CLUSTER TOP TERMS
# ============================================================

def get_cluster_top_terms(X, long_data, features, cluster_labels, n_top_terms=12):
    temp = long_data.copy()
    temp["cluster"] = cluster_labels

    rows = []

    for cluster_id in sorted(temp["cluster"].unique()):
        idx = temp["cluster"].values == cluster_id
        cluster_mean = np.asarray(X[idx].mean(axis=0)).ravel()
        top_idx = cluster_mean.argsort()[::-1][:n_top_terms]
        top_terms = features[top_idx]

        corpus_counts = temp.loc[idx, "corpus_type"].value_counts().to_dict()
        total = sum(corpus_counts.values())

        row = {
            "cluster": cluster_id,
            "top_terms": ", ".join(top_terms),
            "total_documents": total
        }

        for key, value in corpus_counts.items():
            row[f"{key}_count"] = value
            row[f"{key}_percentage"] = value / total * 100

        rows.append(row)

    return pd.DataFrame(rows)

cluster_terms_original_k10 = get_cluster_top_terms(
    X_tfidf,
    long_df,
    feature_names,
    kmeans_outputs_original[10]["labels"],
    n_top_terms=12
)

cluster_terms_lc_k10 = get_cluster_top_terms(
    X_tfidf_lc,
    long_lc_df,
    feature_names_lc,
    kmeans_outputs_lc[10]["labels"],
    n_top_terms=12
)

cluster_terms_original_k10.to_csv(TABLE_DIR / "kmeans_document_cluster_top_terms_original_ai_k10.csv", index=False)
cluster_terms_lc_k10.to_csv(TABLE_DIR / "kmeans_document_cluster_top_terms_length_controlled_ai_k10.csv", index=False)

print("Original AI document cluster top terms:")
display(cluster_terms_original_k10)

# %% [notebook cell 13]
# ============================================================
# CELL 13: TITLE SIMILARITY ANALYSIS
# ============================================================

def paired_similarity_analysis(ai_text_col, label_name):
    pair_texts = (
        work_df["title_clean"].tolist()
        + work_df["human_clean"].tolist()
        + work_df[ai_text_col].tolist()
    )

    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
        norm="l2"
    )

    X = vec.fit_transform(pair_texts)

    n = len(work_df)
    X_title = X[:n]
    X_human = X[n:2*n]
    X_ai = X[2*n:3*n]

    title_human = np.diag(cosine_similarity(X_title, X_human))
    title_ai = np.diag(cosine_similarity(X_title, X_ai))
    human_ai = np.diag(cosine_similarity(X_human, X_ai))

    out = pd.DataFrame({
        "paper_id": work_df["paper_id"],
        "title_vs_human_similarity": title_human,
        "title_vs_ai_similarity": title_ai,
        "human_vs_ai_similarity": human_ai,
        "ai_more_title_dependent": title_ai > title_human
    })

    summary = pd.DataFrame({
        "Comparison": [
            "Title vs Human",
            "Title vs AI",
            "Human vs AI",
            "AI more title-dependent percentage"
        ],
        "Mean_or_Percentage": [
            out["title_vs_human_similarity"].mean(),
            out["title_vs_ai_similarity"].mean(),
            out["human_vs_ai_similarity"].mean(),
            out["ai_more_title_dependent"].mean() * 100
        ],
        "Median": [
            out["title_vs_human_similarity"].median(),
            out["title_vs_ai_similarity"].median(),
            out["human_vs_ai_similarity"].median(),
            np.nan
        ]
    })

    t_result = ttest_rel(out["title_vs_ai_similarity"], out["title_vs_human_similarity"])

    test_summary = pd.DataFrame({
        "test": ["paired_t_test_title_ai_vs_title_human"],
        "t_statistic": [t_result.statistic],
        "p_value": [t_result.pvalue],
        "mean_difference_ai_minus_human": [
            out["title_vs_ai_similarity"].mean() - out["title_vs_human_similarity"].mean()
        ]
    })

    out.to_csv(TABLE_DIR / f"paired_similarity_scores_{label_name}.csv", index=False)
    summary.to_csv(TABLE_DIR / f"similarity_summary_{label_name}.csv", index=False)
    test_summary.to_csv(TABLE_DIR / f"similarity_ttest_{label_name}.csv", index=False)

    return out, summary, test_summary

sim_original, sim_summary_original, sim_test_original = paired_similarity_analysis(
    "ai_clean",
    "original_ai"
)

sim_lc, sim_summary_lc, sim_test_lc = paired_similarity_analysis(
    "ai_length_controlled_clean",
    "length_controlled_ai"
)

print("Original AI similarity summary:")
display(sim_summary_original)
display(sim_test_original)

print("Length-controlled AI similarity summary:")
display(sim_summary_lc)
display(sim_test_lc)

# %% [notebook cell 14]
# ============================================================
# CELL 14: GENERICNESS SCORE
# ============================================================

generic_terms = [
    "comprehensive",
    "potential",
    "healthcare",
    "clinical practice",
    "patient outcomes",
    "future research",
    "framework",
    "integration",
    "understanding",
    "important implications",
    "significant implications",
    "valuable insights",
    "novel approach",
    "critical role",
    "plays a crucial role",
    "improve outcomes",
    "further studies",
    "promising",
    "highlights the importance",
    "in conclusion",
    "this study highlights",
    "this review highlights",
    "future directions",
    "provides insights",
    "broad implications"
]

def genericness_score(text):
    text = str(text).lower()
    total_words = max(len(text.split()), 1)

    count = 0
    matched = []

    for term in generic_terms:
        c = text.count(term)
        if c > 0:
            count += c
            matched.append(term)

    return count / total_words, count, "; ".join(matched)

def compute_genericness(ai_col, label_name):
    temp = work_df.copy()

    human_scores = temp["human_clean"].apply(genericness_score)
    ai_scores = temp[ai_col].apply(genericness_score)

    temp["human_genericness_score"] = human_scores.apply(lambda x: x[0])
    temp["human_generic_term_count"] = human_scores.apply(lambda x: x[1])
    temp["human_generic_terms_found"] = human_scores.apply(lambda x: x[2])

    temp["ai_genericness_score"] = ai_scores.apply(lambda x: x[0])
    temp["ai_generic_term_count"] = ai_scores.apply(lambda x: x[1])
    temp["ai_generic_terms_found"] = ai_scores.apply(lambda x: x[2])

    summary = pd.DataFrame({
        "Corpus": ["Human", "AI"],
        "Mean_Genericness_Score": [
            temp["human_genericness_score"].mean(),
            temp["ai_genericness_score"].mean()
        ],
        "Median_Genericness_Score": [
            temp["human_genericness_score"].median(),
            temp["ai_genericness_score"].median()
        ],
        "Mean_Generic_Term_Count": [
            temp["human_generic_term_count"].mean(),
            temp["ai_generic_term_count"].mean()
        ],
        "Median_Generic_Term_Count": [
            temp["human_generic_term_count"].median(),
            temp["ai_generic_term_count"].median()
        ]
    })

    t_score = ttest_rel(temp["ai_genericness_score"], temp["human_genericness_score"])
    t_count = ttest_rel(temp["ai_generic_term_count"], temp["human_generic_term_count"])

    test_summary = pd.DataFrame({
        "test": [
            "paired_t_test_genericness_score_ai_vs_human",
            "paired_t_test_generic_term_count_ai_vs_human"
        ],
        "t_statistic": [t_score.statistic, t_count.statistic],
        "p_value": [t_score.pvalue, t_count.pvalue],
        "mean_difference_ai_minus_human": [
            temp["ai_genericness_score"].mean() - temp["human_genericness_score"].mean(),
            temp["ai_generic_term_count"].mean() - temp["human_generic_term_count"].mean()
        ]
    })

    temp.to_csv(TABLE_DIR / f"genericness_per_document_{label_name}.csv", index=False)
    summary.to_csv(TABLE_DIR / f"genericness_summary_{label_name}.csv", index=False)
    test_summary.to_csv(TABLE_DIR / f"genericness_ttest_{label_name}.csv", index=False)

    return temp, summary, test_summary

generic_original_df, generic_summary_original, generic_test_original = compute_genericness(
    "ai_clean",
    "original_ai"
)

generic_lc_df, generic_summary_lc, generic_test_lc = compute_genericness(
    "ai_length_controlled_clean",
    "length_controlled_ai"
)

print("Original AI genericness summary:")
display(generic_summary_original)
display(generic_test_original)

print("Length-controlled AI genericness summary:")
display(generic_summary_lc)
display(generic_test_lc)

# %% [notebook cell 15]
# ============================================================
# CELL 15: GENERICNESS PLOT
# ============================================================

generic_plot_df = pd.DataFrame({
    "Corpus": ["Human", "AI-Combined", "AI-Length-Controlled"],
    "Mean Genericness Score": [
        generic_summary_original.loc[generic_summary_original["Corpus"] == "Human", "Mean_Genericness_Score"].values[0],
        generic_summary_original.loc[generic_summary_original["Corpus"] == "AI", "Mean_Genericness_Score"].values[0],
        generic_summary_lc.loc[generic_summary_lc["Corpus"] == "AI", "Mean_Genericness_Score"].values[0]
    ]
})

generic_plot_df.to_csv(TABLE_DIR / "genericness_plot_values.csv", index=False)

plt.figure(figsize=(7, 5))
plt.bar(generic_plot_df["Corpus"], generic_plot_df["Mean Genericness Score"])
plt.ylabel("Mean Genericness Score")
plt.title("Generic Clinical Language Usage")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "genericness_score_comparison.png", dpi=300)
plt.show()

display(generic_plot_df)

# %% [notebook cell 16]
# ============================================================
# CELL 16: CONTRASTIVE WORD CLUSTERING
# ============================================================

def contrastive_word_clustering(X, features, contrastive_df, label_name, n_words_each_side=100, n_clusters=3):
    top_ai_words = contrastive_df.head(n_words_each_side)["term"].tolist()
    top_human_words = contrastive_df.tail(n_words_each_side)["term"].tolist()

    selected_words = list(dict.fromkeys(top_ai_words + top_human_words))
    selected_words = [w for w in selected_words if w in set(features)]

    feature_to_idx = {f: i for i, f in enumerate(features)}
    selected_idx = [feature_to_idx[w] for w in selected_words]

    # word vectors = selected terms x documents
    word_matrix = X[:, selected_idx].T.toarray()

    # Normalize word vectors
    norms = np.linalg.norm(word_matrix, axis=1, keepdims=True)
    word_matrix_norm = word_matrix / np.maximum(norms, 1e-12)

    km = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=30
    )
    km_labels = km.fit_predict(word_matrix_norm)

    agg = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )
    hc_labels = agg.fit_predict(word_matrix_norm)

    word_info = pd.DataFrame({
        "term": selected_words,
        "kmeans_word_cluster": km_labels,
        "hierarchical_word_cluster": hc_labels
    })

    contrast_lookup = contrastive_df.set_index("term")["tfidf_difference_ai_minus_human"].to_dict()
    word_info["tfidf_difference_ai_minus_human"] = word_info["term"].map(contrast_lookup)
    word_info["dominance"] = np.where(
        word_info["tfidf_difference_ai_minus_human"] > 0,
        "AI-dominant",
        "Human-dominant"
    )

    def summarize_clusters(cluster_col):
        rows = []
        for cid in sorted(word_info[cluster_col].unique()):
            subset = word_info[word_info[cluster_col] == cid]

            ai_count = (subset["dominance"] == "AI-dominant").sum()
            human_count = (subset["dominance"] == "Human-dominant").sum()
            total = len(subset)

            top_terms = (
                subset
                .assign(abs_score=subset["tfidf_difference_ai_minus_human"].abs())
                .sort_values("abs_score", ascending=False)
                .head(15)["term"]
                .tolist()
            )

            rows.append({
                "cluster_id": cid,
                "algorithm": cluster_col,
                "total_words": total,
                "ai_dominant_words": ai_count,
                "human_dominant_words": human_count,
                "ai_ratio": ai_count / total if total else np.nan,
                "top_terms": ", ".join(top_terms)
            })
        return pd.DataFrame(rows)

    km_summary = summarize_clusters("kmeans_word_cluster")
    hc_summary = summarize_clusters("hierarchical_word_cluster")

    word_info.to_csv(TABLE_DIR / f"contrastive_word_clusters_{label_name}.csv", index=False)
    km_summary.to_csv(TABLE_DIR / f"kmeans_contrastive_word_cluster_summary_{label_name}.csv", index=False)
    hc_summary.to_csv(TABLE_DIR / f"hierarchical_contrastive_word_cluster_summary_{label_name}.csv", index=False)

    # PCA/SVD 2D visualization
    svd = TruncatedSVD(n_components=2, random_state=RANDOM_STATE)
    word_2d = svd.fit_transform(word_matrix_norm)

    word_vis = word_info.copy()
    word_vis["x"] = word_2d[:, 0]
    word_vis["y"] = word_2d[:, 1]
    word_vis.to_csv(TABLE_DIR / f"contrastive_word_2d_coordinates_{label_name}.csv", index=False)

    plt.figure(figsize=(8, 6))
    for dom in ["AI-dominant", "Human-dominant"]:
        sub = word_vis[word_vis["dominance"] == dom]
        plt.scatter(sub["x"], sub["y"], s=25, alpha=0.7, label=dom)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.title(f"Contrastive Word Space: {label_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"contrastive_word_space_{label_name}.png", dpi=300)
    plt.show()

    return word_info, km_summary, hc_summary, word_vis, word_matrix_norm

word_info_original, word_km_summary_original, word_hc_summary_original, word_vis_original, word_matrix_original = contrastive_word_clustering(
    X_tfidf,
    feature_names,
    contrastive_original,
    label_name="original_ai",
    n_words_each_side=100,
    n_clusters=3
)

word_info_lc, word_km_summary_lc, word_hc_summary_lc, word_vis_lc, word_matrix_lc = contrastive_word_clustering(
    X_tfidf_lc,
    feature_names_lc,
    contrastive_lc,
    label_name="length_controlled_ai",
    n_words_each_side=100,
    n_clusters=3
)

print("Original AI contrastive word cluster summary:")
display(word_km_summary_original)

# %% [notebook cell 17]
# ============================================================
# CELL 17: DENDROGRAM OF TOP CONTRASTIVE WORDS
# ============================================================

def plot_contrastive_word_dendrogram(X, features, contrastive_df, label_name, n_each_side=30):
    top_ai = contrastive_df.head(n_each_side)["term"].tolist()
    top_human = contrastive_df.tail(n_each_side)["term"].tolist()
    selected_words = list(dict.fromkeys(top_ai + top_human))

    feature_to_idx = {f: i for i, f in enumerate(features)}
    selected_words = [w for w in selected_words if w in feature_to_idx]
    selected_idx = [feature_to_idx[w] for w in selected_words]

    word_matrix = X[:, selected_idx].T.toarray()
    norms = np.linalg.norm(word_matrix, axis=1, keepdims=True)
    word_matrix_norm = word_matrix / np.maximum(norms, 1e-12)

    Z = linkage(word_matrix_norm, method="ward")

    plt.figure(figsize=(14, 7))
    dendrogram(
        Z,
        labels=selected_words,
        leaf_rotation=90,
        leaf_font_size=8
    )
    plt.title(f"Hierarchical Clustering Dendrogram of Contrastive Words: {label_name}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"dendrogram_contrastive_words_{label_name}.png", dpi=300)
    plt.show()

plot_contrastive_word_dendrogram(
    X_tfidf,
    feature_names,
    contrastive_original,
    label_name="original_ai",
    n_each_side=30
)

plot_contrastive_word_dendrogram(
    X_tfidf_lc,
    feature_names_lc,
    contrastive_lc,
    label_name="length_controlled_ai",
    n_each_side=30
)

# %% [notebook cell 18]
# ============================================================
# CELL 18: 2D DOCUMENT VISUALIZATION
# ============================================================

def plot_document_2d(X, long_data, label_name):
    svd = TruncatedSVD(n_components=2, random_state=RANDOM_STATE)
    X_2d = svd.fit_transform(X)

    vis_df = long_data.copy()
    vis_df["x"] = X_2d[:, 0]
    vis_df["y"] = X_2d[:, 1]

    vis_df.to_csv(TABLE_DIR / f"document_2d_coordinates_{label_name}.csv", index=False)

    plt.figure(figsize=(8, 6))
    for corpus_type in vis_df["corpus_type"].unique():
        subset = vis_df[vis_df["corpus_type"] == corpus_type]
        plt.scatter(
            subset["x"],
            subset["y"],
            s=10,
            alpha=0.6,
            label=corpus_type
        )

    plt.xlabel("SVD Component 1")
    plt.ylabel("SVD Component 2")
    plt.title(f"2D Projection of Documents: {label_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"document_2d_projection_{label_name}.png", dpi=300)
    plt.show()

    return vis_df

doc_vis_original = plot_document_2d(
    X_tfidf,
    long_df,
    label_name="original_ai"
)

doc_vis_lc = plot_document_2d(
    X_tfidf_lc,
    long_lc_df,
    label_name="length_controlled_ai"
)

# %% [notebook cell 19]
# ============================================================
# CELL 19: FINAL SUMMARY TABLE
# ============================================================

summary = {
    "clean_paired_records": int(len(work_df)),
    "original_long_documents": int(len(long_df)),
    "length_controlled_long_documents": int(len(long_lc_df)),

    "mean_human_word_count": float(work_df["human_word_count"].mean()),
    "mean_ai_combined_word_count": float(work_df["ai_word_count"].mean()),
    "mean_ai_length_controlled_word_count": float(work_df["ai_length_controlled_word_count"].mean()),

    "tfidf_original_num_features": int(X_tfidf.shape[1]),
    "tfidf_length_controlled_num_features": int(X_tfidf_lc.shape[1]),

    "mean_title_vs_human_similarity_original": float(sim_summary_original.loc[0, "Mean_or_Percentage"]),
    "mean_title_vs_ai_similarity_original": float(sim_summary_original.loc[1, "Mean_or_Percentage"]),
    "mean_human_vs_ai_similarity_original": float(sim_summary_original.loc[2, "Mean_or_Percentage"]),
    "ai_more_title_dependent_percentage_original": float(sim_summary_original.loc[3, "Mean_or_Percentage"]),

    "mean_title_vs_human_similarity_length_controlled": float(sim_summary_lc.loc[0, "Mean_or_Percentage"]),
    "mean_title_vs_ai_similarity_length_controlled": float(sim_summary_lc.loc[1, "Mean_or_Percentage"]),
    "mean_human_vs_ai_similarity_length_controlled": float(sim_summary_lc.loc[2, "Mean_or_Percentage"]),
    "ai_more_title_dependent_percentage_length_controlled": float(sim_summary_lc.loc[3, "Mean_or_Percentage"]),

    "mean_human_genericness_original": float(generic_summary_original.loc[0, "Mean_Genericness_Score"]),
    "mean_ai_genericness_original": float(generic_summary_original.loc[1, "Mean_Genericness_Score"]),

    "mean_human_genericness_length_controlled": float(generic_summary_lc.loc[0, "Mean_Genericness_Score"]),
    "mean_ai_genericness_length_controlled": float(generic_summary_lc.loc[1, "Mean_Genericness_Score"]),

    "best_kmeans_silhouette_original": float(kmeans_metrics_original["silhouette_score"].max()),
    "best_kmeans_k_original": int(kmeans_metrics_original.loc[kmeans_metrics_original["silhouette_score"].idxmax(), "k"]),

    "best_kmeans_silhouette_length_controlled": float(kmeans_metrics_lc["silhouette_score"].max()),
    "best_kmeans_k_length_controlled": int(kmeans_metrics_lc.loc[kmeans_metrics_lc["silhouette_score"].idxmax(), "k"])
}

summary_df = pd.DataFrame(list(summary.items()), columns=["Metric", "Value"])
summary_df.to_csv(TABLE_DIR / "final_summary_table.csv", index=False)

with open(OUTPUT_DIR / "final_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

display(summary_df)

# %% [notebook cell 20]
# ============================================================
# CELL 20: AUTO-GENERATE RESULT INTERPRETATION TEXT
# ============================================================

def fmt(x, digits=4):
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)

top_ai_terms = ", ".join(top_ai_original.head(10)["term"].tolist())
top_human_terms = ", ".join(top_human_original.head(10)["term"].tolist())

top_ai_terms_lc = ", ".join(top_ai_lc.head(10)["term"].tolist())
top_human_terms_lc = ", ".join(top_human_lc.head(10)["term"].tolist())

ai_generic_original = generic_summary_original.loc[1, "Mean_Genericness_Score"]
human_generic_original = generic_summary_original.loc[0, "Mean_Genericness_Score"]

ai_generic_lc = generic_summary_lc.loc[1, "Mean_Genericness_Score"]
human_generic_lc = generic_summary_lc.loc[0, "Mean_Genericness_Score"]

title_ai_original = sim_summary_original.loc[1, "Mean_or_Percentage"]
title_human_original = sim_summary_original.loc[0, "Mean_or_Percentage"]

title_ai_lc = sim_summary_lc.loc[1, "Mean_or_Percentage"]
title_human_lc = sim_summary_lc.loc[0, "Mean_or_Percentage"]

interpretation = f"""
RESULT INTERPRETATION DRAFT

Dataset:
The cleaned dataset contains {len(work_df)} paired medical paper records.
The mean word count of human abstracts is {fmt(work_df["human_word_count"].mean(), 2)}, while the mean word count of AI-combined abstracts is {fmt(work_df["ai_word_count"].mean(), 2)}.
Because AI-combined abstracts are longer by construction, a length-controlled AI version was also created by truncating each AI-combined abstract to the word count of its paired human abstract.

Contrastive TF-IDF:
The most AI-combined distinctive terms include: {top_ai_terms}.
The most human-distinctive terms include: {top_human_terms}.

Length-Controlled Contrastive TF-IDF:
After length control, the most AI-distinctive terms include: {top_ai_terms_lc}.
The most human-distinctive terms include: {top_human_terms_lc}.

Genericness:
The mean genericness score of human abstracts is {fmt(human_generic_original)}, while the mean genericness score of AI-combined abstracts is {fmt(ai_generic_original)}.
After length control, the mean genericness score of human abstracts is {fmt(human_generic_lc)}, while the mean genericness score of length-controlled AI abstracts is {fmt(ai_generic_lc)}.

Title Similarity:
The mean title-human similarity is {fmt(title_human_original)}, while the mean title-AI-combined similarity is {fmt(title_ai_original)}.
After length control, the mean title-human similarity is {fmt(title_human_lc)}, while the mean title-AI similarity is {fmt(title_ai_lc)}.

Topic Modeling:
NMF topic modeling was used to identify topic prevalence shifts between human and AI-combined corpora.
Topics with positive AI-human shifts indicate AI-amplified topics, while negative shifts indicate topics more common in human abstracts.

Clustering:
KMeans document clustering was used as an exploratory baseline.
If silhouette scores are low, clustering should be presented as supporting evidence rather than the main finding.

Main Conclusion:
The Python-only contrastive mining workflow shows whether multi-generator, title-based AI-combined medical abstracts differ from human abstracts in vocabulary, topic prevalence, genericness, and title dependence.
"""

with open(OUTPUT_DIR / "result_interpretation_draft.txt", "w", encoding="utf-8") as f:
    f.write(interpretation)

print(interpretation)

# %% [notebook cell 21]
# ============================================================
# CELL 21: OUTPUT CHECKLIST
# ============================================================

expected_files = [
    TABLE_DIR / "clean_paired_dataset.csv",
    TABLE_DIR / "dataset_statistics.csv",
    TABLE_DIR / "contrastive_tfidf_original_ai.csv",
    TABLE_DIR / "contrastive_tfidf_length_controlled_ai.csv",
    TABLE_DIR / "python_keyness_logratio_original_ai.csv",
    TABLE_DIR / "python_keyness_logratio_length_controlled_ai.csv",
    TABLE_DIR / "nmf_topics_original_ai_k10.csv",
    TABLE_DIR / "nmf_topic_prevalence_shift_original_ai_k10.csv",
    TABLE_DIR / "kmeans_document_clustering_metrics_original_ai.csv",
    TABLE_DIR / "similarity_summary_original_ai.csv",
    TABLE_DIR / "genericness_summary_original_ai.csv",
    TABLE_DIR / "contrastive_word_clusters_original_ai.csv",
    TABLE_DIR / "final_summary_table.csv",
    OUTPUT_DIR / "final_summary.json",
    OUTPUT_DIR / "result_interpretation_draft.txt",
    FIG_DIR / "word_count_distribution.png",
    FIG_DIR / "contrastive_terms_original_ai.png",
    FIG_DIR / "contrastive_terms_length_controlled_ai.png",
    FIG_DIR / "nmf_topic_shift_heatmap_original_ai.png",
    FIG_DIR / "genericness_score_comparison.png",
    FIG_DIR / "document_2d_projection_original_ai.png",
    FIG_DIR / "contrastive_word_space_original_ai.png",
    FIG_DIR / "dendrogram_contrastive_words_original_ai.png"
]

checklist = []

for path in expected_files:
    checklist.append({
        "file": str(path.relative_to(PROJECT_ROOT)),
        "exists": path.exists()
    })

checklist_df = pd.DataFrame(checklist)
checklist_df.to_csv(OUTPUT_DIR / "output_checklist.csv", index=False)

display(checklist_df)

missing = checklist_df[checklist_df["exists"] == False]

if len(missing) == 0:
    print("All expected outputs were generated successfully.")
else:
    print("Missing files:")
    display(missing)

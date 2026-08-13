# The Generative Shift: A Lexical and Thematic Analysis of Human and AI-Generated Abstracts

An AIUB Data Warehousing and Data Mining course project comparing paired human-written and AI-combined medical/scientific abstracts. The analysis examines lexical contrast, topic prevalence, document clustering, title similarity, and generic academic/clinical language before and after controlling for the AI texts' greater length.

This is an academic text-mining study, not a production AI detector. The observed patterns are specific to the studied corpus and should not be treated as proof of authorship for individual documents.

## Academic Context and Authorship

The project was completed for the **Data Warehousing and Data Mining** course at **American International University-Bangladesh (AIUB)**.

**Role:** First Author and Project Leader in a group-authored academic project; contributed across methodology development, dataset and corpus preparation, implementation, experimental analysis, verification, interpretation, visualization, coordination, manuscript preparation, and final verification. This statement does not imply sole authorship.

**Authors, in the paper's order:**

1. Md. Tariqul Islam
2. Md. Labeeb Ashhab
3. MD. Abu Jar Gifari

The included PDF is presented as the project's [research paper/manuscript](paper/generative_shift_human_ai_abstracts.pdf). Its conference-style template and placeholder metadata are not treated as evidence of peer-reviewed publication, acceptance, or a DOI.

## Research Question

The project asks whether human and AI-combined abstracts differ systematically in vocabulary, thematic prevalence, genericness, semantic similarity, and exploratory cluster composition—and whether those differences remain after the AI abstracts are shortened to approximately the word count of their paired human abstracts.

## Dataset

The included [course-project dataset](data/DWM_abstracts_medi.csv) has 1,996 rows and three fields:

- `title`: scientific paper title
- `abstract`: original human-written abstract
- `ai_generated_abstract`: AI-combined abstract

After removing the one record with a missing AI abstract and checking exact duplicates, the executable workflow uses **1,995 paired records**. Each comparison is represented in long form as 3,990 documents: 1,995 human abstracts plus either 1,995 original AI-combined abstracts or 1,995 length-controlled AI abstracts.

The repository identifies this as the dataset used for the course research project. It does not invent a separate hosting URL, DOI, or external dataset identifier.

### Paper-Described Dataset Construction

The paper describes collecting human medical/scientific abstracts from MEDLINE/PubMed and generating AI abstracts from article titles with GPT-4o, Claude 3.5 Sonnet, and Gemini 1.5 Pro before creating an AI-combined representation. This repository analyzes the resulting paired corpus. It does **not** contain the original LLM-generation scripts, call external LLM APIs, or reproduce that generation stage.

## Analysis Pipeline

1. Automatically detect the title, human-abstract, and AI-abstract columns.
2. Remove null paired records and exact duplicates.
3. Convert text to lowercase; remove HTML tags, URLs, newlines, and tabs; and normalize whitespace.
4. Construct original and length-controlled paired corpora.
5. Calculate corpus statistics and word-count distributions.
6. Build TF-IDF representations for original and length-controlled comparisons.
7. Run contrastive TF-IDF and chi-square/log-ratio term association.
8. Fit NMF topic models and calculate topic-prevalence shifts.
9. Reduce document vectors with TruncatedSVD and perform exploratory K-Means clustering.
10. Evaluate cluster structure and composition.
11. Compare paired title/abstract similarities and genericness scores with paired t-tests.
12. Cluster contrastive words with K-Means and Agglomerative/Ward methods and generate dendrograms.

## Length-Controlled Validation

The original AI-combined abstracts are substantially longer than the human abstracts. For every paired record, the workflow truncates the AI text to at most the human text's word count. It then repeats the principal lexical, topic, clustering, similarity, genericness, and visualization stages. This control tests whether observed differences are solely an artifact of AI verbosity.

## TF-IDF and Contrastive Lexical Mining

Both comparisons use `TfidfVectorizer` with:

- English stop-word removal
- unigrams and bigrams through `ngram_range=(1, 2)`
- `min_df=5` and `max_df=0.80`
- sublinear term frequency
- L2 normalization

For every term, the analysis calculates mean AI TF-IDF, mean human TF-IDF, and the AI-minus-human difference. Positive values indicate stronger association with the AI corpus; negative values indicate stronger association with the human corpus.

The keyness-style analysis separately counts tokens, filters low-frequency terms, forms 2×2 contingency tables, applies Pearson chi-square through `chi2_contingency`, and ranks terms using a smoothed log2 ratio. It is not a G²/log-likelihood implementation.

## NMF Topic Modeling and Topic Shifts

Non-Negative Matrix Factorization is run independently for the original and length-controlled comparisons using:

- `n_components=10`
- `init="nndsvda"`
- `max_iter=800`
- `random_state=42`

The workflow records top terms, document-topic assignments, topic strengths, human and AI topic prevalence, and AI-minus-human prevalence shifts. Positive shifts identify topics amplified in the AI corpus; negative shifts identify topics retained more strongly in the human corpus.

## Document Clustering

TF-IDF documents are reduced to up to 100 components with **TruncatedSVD**, not PCA. K-Means is then evaluated with:

- `k=5`, `k=10`, and `k=15`
- `n_init=20`
- `random_state=42`

Validation uses Silhouette Score, Davies–Bouldin Score, and Calinski–Harabasz Score. Cluster interpretation includes document counts, human/AI counts and percentages, and top mean-TF-IDF terms. The low silhouette values make this exploratory supporting evidence rather than a claim of strong document-class separation.

## Similarity and Statistical Testing

Paired TF-IDF cosine similarity is calculated for:

- title versus human abstract
- title versus AI abstract
- human versus AI abstract
- the percentage of pairs where the AI abstract is more title-dependent

The analysis repeats these comparisons after length control and applies `ttest_rel` to the paired title–AI and title–human scores. The detected title-dependence difference is statistically significant but numerically small, so it is described as **mild title dependence**.

## Genericness Analysis

A fixed lexicon of generic academic and clinical expressions—such as `comprehensive`, `healthcare`, `patient outcomes`, `future research`, and `integration`—is counted in each document. Counts are normalized by total words to produce a Genericness Score. The workflow reports mean and median scores, generic-term counts, and paired t-tests for both the original and length-controlled comparisons.

## Contrastive Word Clustering

The 100 most AI-associated and 100 most human-associated TF-IDF terms are represented as term-by-document vectors and normalized. The workflow then applies:

- K-Means with three clusters, `n_init=30`, and `random_state=42`
- Agglomerative clustering with Ward linkage and three clusters
- AI/Human dominance counts, AI ratios, and discriminative terms per cluster
- two-dimensional TruncatedSVD word projections
- Ward-linkage hierarchical dendrograms for selected contrastive words

Agglomerative/Ward clustering is applied to selected contrastive **words**, not to the full document collection.

## Results

### Locally Reproduced Results

The portable Python export was executed from the repository root with the included CSV. All expected outputs were generated, and the principal reproduced values match the stored notebook and paper results at their reported precision.

| Measure | Human | Original AI | Length-Controlled AI |
| --- | ---: | ---: | ---: |
| Documents | 1,995 | 1,995 | 1,995 |
| Mean word count | 152.3509 | 402.0025 | 151.7378 |
| Median word count | 143 | 394 | 143 |
| Vocabulary size | 25,298 | 24,694 | 17,144 |
| Mean Genericness Score | 0.007269 | 0.022570 | 0.021859 |

| Reproduced measure | Original comparison | Length-controlled comparison |
| --- | ---: | ---: |
| TF-IDF dimensions | 3,990 × 21,159 | 3,990 × 12,822 |
| Best K-Means silhouette | 0.059102 (`k=10`) | 0.075257 (`k=15`) |
| Title–AI minus title–human mean difference | 0.011495 | 0.011661 |
| AI more title-dependent | 54.0351% | 54.2857% |

### Stored Notebook and Paper Results

The notebook retains its historical stored tables and figures, even though its execution-count fields are empty. The paper reports the same central corpus, lexical, topic, clustering, similarity, and genericness values. These historical outputs are preserved independently from the freshly generated files under `results/`.

### Main Findings

- AI-combined abstracts were considerably longer before length control.
- AI-associated vocabulary emphasized broad explanatory and clinical-impact language; several differences remained after length control.
- NMF showed stronger AI prevalence in broad healthcare/patient-outcome and explanatory topics, while multiple specific medical subdomains were relatively more prevalent in the human corpus.
- Genericness remained higher for AI text after controlling for length.
- Title dependence was statistically detectable but small.
- Low document-clustering silhouette scores require cautious interpretation; lexical contrast, topic shifts, genericness, and paired length control are the stronger evidence in this dataset.

## Representative Visualizations

![Word-count distribution](results/figures/word_count_distribution.png)

![Length-controlled contrastive TF-IDF terms](results/figures/contrastive_terms_length_controlled_ai.png)

![Original NMF topic-prevalence shift](results/figures/nmf_topic_shift_heatmap_original_ai.png)

![Genericness comparison](results/figures/genericness_score_comparison.png)

All 12 reproduced figures and the publishable result tables are available under [`results/`](results/).

## Repository Structure

```text
generative-shift-medical-abstracts/
├── README.md
├── .gitignore
├── requirements.txt
├── data/
│   └── DWM_abstracts_medi.csv
├── notebooks/
│   └── generative_shift_medical_abstracts.ipynb
├── src/
│   └── contrastive_topic_mining.py
├── paper/
│   └── generative_shift_human_ai_abstracts.pdf
├── results/
│   ├── figures/
│   ├── tables/
│   ├── final_summary.json
│   ├── output_checklist.csv
│   ├── result_interpretation_draft.txt
│   ├── tfidf_settings.json
│   └── README.md
└── source_material/
    └── README.md
```

The notebook is the authoritative implementation. The Python script is a faithful export of its 21 code cells with only repository-path and standalone-display support added. Duplicate authoritative originals are retained locally for hash verification and ignored by Git. Large per-document derived CSVs that repeat the full abstract text are also reproducible locally but excluded from version control; summary, term-level, topic, cluster, test, and word-coordinate tables are published.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the environment before installing dependencies. The runtime uses NumPy, pandas, Matplotlib, SciPy, scikit-learn, IPython, and Jupyter.

## Usage

Run the complete portable script from the repository root:

```bash
python src/contrastive_topic_mining.py
```

Or open the notebook:

```bash
jupyter notebook notebooks/generative_shift_medical_abstracts.ipynb
```

Both implementations read `data/DWM_abstracts_medi.csv` and write generated artifacts to `results/`. The notebook preserves historical outputs; rerunning it will update its live session outputs but does not alter the original source notebook retained outside this repository.

## Reproducibility Notes

- Dataset and output paths are repository-relative.
- NMF, TruncatedSVD, and K-Means use fixed random states where supported.
- The locally reproduced run used Python 3.13.2, NumPy 2.5.2, pandas 3.0.5, Matplotlib 3.11.1, SciPy 1.18.0, scikit-learn 1.9.0, IPython 9.16.1, and Jupyter 1.1.1.
- No LLM-generation stage was rerun, and no external LLM APIs are used.
- Paper-described WordNet lemmatization, CountVectorizer analysis, hierarchical document clustering, cluster sum-of-squares, cluster-assignment chi-square testing, and topic-coherence evaluation are not claimed as executable notebook steps.

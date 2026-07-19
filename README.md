# Email Topic Analysis

**Domain:** Customer Support / Text Mining  
**Dataset:** 20 Newsgroups (scikit-learn) — 4 hardware/software categories, ~3,900 documents

## Business Problem

Large companies that receive thousands of customer support tickets and complaints every week via multiple channels (email, online forms, support platforms) struggle to read and categorize this data manually. They cannot extract patterns to understand what customers are complaining about the most, or whether multiple customers are reporting the same critical issue simultaneously.

**Target Companies:** Tech companies, internet service providers, e-commerce platforms, and any organization with a massive user base that relies on digital customer support systems.

## Approach

1. **Data Preprocessing** — Strip email headers, quoted replies, and noise from raw text documents
2. **Exploratory Analysis** — Analyze document length distributions and most frequent terms
3. **Feature Engineering** — Convert text to a TF-IDF Document-Term Matrix
4. **Dimensionality Reduction** — Apply Truncated SVD (Latent Semantic Analysis) to discover latent topics
5. **Topic Discovery** — Identify and interpret the discovered topics using top-weighted terms
6. **Similarity Detection** — Find semantically similar customer complaints using cosine similarity
7. **Evaluation** — Validate topics with explained variance, topic-category alignment, and coherence scores

## Key Findings

- SVD successfully separated the 4 hardware/software categories into distinct latent topics
- Strong topic-category alignment observed between discovered topics and ground-truth labels
- Documents discussing similar issues cluster tightly in the latent semantic space (cosine similarity > 0.95 for top pairs)
- Preprocessing (header/quote stripping) significantly improved topic quality

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run notebook
jupyter notebook EmailTopicAnalysis.ipynb
```

## Project Structure

```
Email Topic Analysis/
├── EmailTopicAnalysis.ipynb   # Main analysis notebook
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset Source

The [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#newsgroups-dataset) dataset is loaded directly via `scikit-learn`. Four hardware/software categories are selected:
- `comp.sys.ibm.pc.hardware`
- `comp.sys.mac.hardware`
- `comp.windows.x`
- `sci.electronics`

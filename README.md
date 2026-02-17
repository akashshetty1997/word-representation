# CS6120 Assignment 3 - Word Representation

This repository contains:
- `Part1/part1.py` for Part I (TF-IDF, Word2Vec, t-SNE)
- `Part2/part2.py` for Part II (Analogy evaluation, antonym analysis, bonus)
- Pre-generated outputs in `Part1/outputs/` and `Part2/outputs/`

## 1) Environment Setup

```bash
cd word-representation
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 2) Data Setup

- Download quotes dataset from https://www.kaggle.com/datasets/manann/quotes-500k and place in `data/quotes.csv`
- Download analogy test file:
```bash
curl -o ./data/word-test.v1.txt https://raw.githubusercontent.com/viniciusarruda/word2vec/main/dataset/word-test.v1.txt
```

## 3) Run Part I

```bash
python Part1/part1.py
```

Expected output files in `Part1/outputs/`:
- `part1_top_words.csv`
- `part1_tfidf_comparison.csv`
- `part1_w2v_A_queries.json`
- `part1_w2v_B_queries.json`
- `part1_tsne_A.png`
- `part1_tsne_B.png`

Trained models saved in `Part1/trained_models/`:
- `w2v_A.model`
- `w2v_B.model`

## 4) Run Part II

Part 2 requires internet on first run to download pretrained embeddings (~1.3GB total).

```bash
python Part2/part2.py
```

Expected output files in `Part2/outputs/`:
- `analogy_accuracy_emb1.csv` (GloVe results)
- `analogy_accuracy_emb2.csv` (FastText results)
- `similar_words_emb1.csv`
- `similar_words_emb2.csv`
- `bonus_accuracy_emb1.csv`
- `bonus_accuracy_emb2.csv`

## 5) Quick Output Checks

```bash
cat Part1/outputs/part1_top_words.csv
cat Part1/outputs/part1_tfidf_comparison.csv
cat Part1/outputs/part1_w2v_A_queries.json
cat Part2/outputs/analogy_accuracy_emb1.csv
cat Part2/outputs/analogy_accuracy_emb2.csv
```

## 6) Project Structure

```
word-representation/
├── data/
│   ├── quotes.csv
│   ├── word-test.v1.txt
│   └── bonus_analogies.txt
├── Part1/
│   ├── part1.py
│   ├── outputs/
│   └── trained_models/
├── Part2/
│   ├── part2.py
│   └── outputs/
├── report/
│   ├── report.tex
│   └── report.pdf
├── requirements.txt
└── README.md
```

## 7) Embeddings Used (Part II)

- GloVe: `glove-wiki-gigaword-300` (via gensim downloader)
- FastText: `fasttext-wiki-news-subwords-300` (via gensim downloader)
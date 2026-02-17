import pandas as pd
import numpy as np
import json
import os
import re
from collections import Counter
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from gensim.models import Word2Vec
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm

out_dir = "./Part1/outputs"
os.makedirs(out_dir, exist_ok=True)
os.makedirs("./Part1/trained_models", exist_ok=True)

df = pd.read_csv("./data/quotes.csv")
df = df.dropna(subset=["quote", "author"])
print(f"Loaded {len(df)} quotes from {df['author'].nunique()} authors")

stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return words

author_docs = df.groupby('author')['quote'].apply(lambda x: ' '.join(x)).reset_index()
author_docs.columns = ['author', 'document']

chosen_authors = ['Debasish Mridha', 'Sunday Adelaja', 'Mehmet Murat ildan']
chosen_docs = author_docs[author_docs['author'].isin(chosen_authors)].copy()
chosen_docs = chosen_docs.reset_index(drop=True)

docs_tokens = {}
for _, row in chosen_docs.iterrows():
    docs_tokens[row['author']] = preprocess(row['document'])

freq_rows = []
for author, tokens in docs_tokens.items():
    filtered = [w for w in tokens if len(w) >= 4]
    top2 = Counter(filtered).most_common(2)
    for word, count in top2:
        freq_rows.append({"author": author, "word": word, "count": count})

freq_df = pd.DataFrame(freq_rows)
freq_df.to_csv(f"{out_dir}/part1_top_words.csv", index=False)

N = len(docs_tokens)

def compute_tf(word, tokens):
    return tokens.count(word) / len(tokens)

def compute_df(word, all_tokens):
    return sum(1 for tokens in all_tokens.values() if word in set(tokens))

def compute_idf(word, all_tokens):
    df_count = compute_df(word, all_tokens)
    return np.log((N + 1) / (df_count + 1)) + 1

tfidf_rows = []
for _, r in freq_df.iterrows():
    author = r["author"]
    word = r["word"]
    tf = compute_tf(word, docs_tokens[author])
    idf = compute_idf(word, docs_tokens)
    tfidf_rows.append({
        "author": author,
        "word": word,
        "tf": round(tf, 6),
        "idf": round(idf, 4),
        "tfidf": round(tf * idf, 6)
    })

tfidf_df = pd.DataFrame(tfidf_rows)
tfidf_df.to_csv(f"{out_dir}/part1_tfidf_comparison.csv", index=False)

print("Tokenizing quotes for Word2Vec...")
sentences = [preprocess(q) for q in tqdm(df['quote'].tolist(), desc="Tokenizing")]
sentences = [s for s in sentences if len(s) >= 2]

configs = [
    {"name": "A", "window": 3, "vector_size": 50, "negative": 3},
    {"name": "B", "window": 7, "vector_size": 150, "negative": 10},
]

key_words = ["imagination", "fear", "understanding", "discovery", "science"]

for cfg in configs:
    print(f"Training Word2Vec Config {cfg['name']}...")
    model = Word2Vec(
        sentences, vector_size=cfg["vector_size"], window=cfg["window"],
        negative=cfg["negative"], sg=1, min_count=5, workers=4, epochs=5
    )
    model.save(f"./Part1/trained_models/w2v_{cfg['name']}.model")

    ms = model.wv.most_similar(positive=["imagination"], topn=10)
    sim = float(model.wv.similarity("fear", "knowledge"))
    with open(f"{out_dir}/part1_w2v_{cfg['name']}_queries.json", "w") as f:
        json.dump({
            "config": cfg,
            "most_similar_imagination": ms,
            "similarity_fear_knowledge": sim
        }, f, indent=2)

    all_words = []
    for w in key_words:
        if w in model.wv:
            all_words.append(w)
            for s_word, _ in model.wv.most_similar(w, topn=12):
                all_words.append(s_word)

    seen = set()
    unique_words = []
    for w in all_words:
        if w not in seen:
            seen.add(w)
            unique_words.append(w)

    vectors = np.array([model.wv[w] for w in unique_words])
    perp = min(30, max(5, len(unique_words) // 3))
    reduced = TSNE(n_components=2, init='pca', learning_rate='auto', perplexity=perp).fit_transform(vectors)

    plt.figure(figsize=(12, 9))
    plt.scatter(reduced[:, 0], reduced[:, 1], c='steelblue', s=60)
    for i, w in enumerate(unique_words):
        plt.annotate(w, (reduced[i, 0], reduced[i, 1]), fontsize=8)
    plt.title(f"t-SNE - Config {cfg['name']} (window={cfg['window']}, dim={cfg['vector_size']}, neg={cfg['negative']})")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/part1_tsne_{cfg['name']}.png", dpi=200)
    plt.close()

print("\nPart I done.")
print(f"Wrote: {out_dir}/part1_top_words.csv")
print(f"Wrote: {out_dir}/part1_tfidf_comparison.csv")
print(f"Wrote: {out_dir}/part1_w2v_A_queries.json and {out_dir}/part1_w2v_B_queries.json")
print(f"Wrote: {out_dir}/part1_tsne_A.png and {out_dir}/part1_tsne_B.png")
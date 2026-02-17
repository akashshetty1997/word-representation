import os
import csv
import json
import numpy as np
import gensim.downloader as api
from gensim.models import KeyedVectors
from tqdm import tqdm

out_dir = "./Part2/outputs"
os.makedirs(out_dir, exist_ok=True)

REQUIRED_GROUPS = {
    "capital-world", "currency", "city-in-state", "family",
    "gram1-adjective-to-adverb", "gram2-opposite",
    "gram3-comparative", "gram6-nationality-adjective",
}

def load_analogies(path, allowed_groups=REQUIRED_GROUPS):
    groups = {}
    current = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(":"):
                name = line[1:].strip()
                if allowed_groups is None or name in allowed_groups:
                    current = name
                    if current not in groups:
                        groups[current] = []
                else:
                    current = None
                continue
            if current is None:
                continue
            parts = line.split()
            if len(parts) == 4:
                groups[current].append(tuple(parts))
    return groups

def resolve(word, kv):
    if word in kv:
        return word
    low = word.lower()
    if low in kv:
        return low
    return None

def predict(kv, a, b, c):
    ra, rb, rc = resolve(a, kv), resolve(b, kv), resolve(c, kv)
    if ra is None or rb is None or rc is None:
        return None
    target = kv[rb] - kv[ra] + kv[rc]
    exclude = {ra, rb, rc}
    candidates = kv.similar_by_vector(target, topn=50)
    for word, _ in candidates:
        if word not in exclude:
            return word
    return None

def evaluate(kv, groups):
    results = {}
    total_correct, total_answered = 0, 0

    for group, questions in groups.items():
        correct, answered = 0, 0
        for a, b, c, d_gold in tqdm(questions, desc=f"  {group}", leave=False):
            pred = predict(kv, a, b, c)
            if pred is None:
                continue
            answered += 1
            d_resolved = resolve(d_gold, kv)
            if d_resolved and pred == d_resolved:
                correct += 1

        acc = correct / answered if answered else 0.0
        results[group] = {"correct": correct, "answered": answered, "accuracy": acc}
        total_correct += correct
        total_answered += answered

    results["_overall_"] = {
        "correct": total_correct,
        "answered": total_answered,
        "accuracy": total_correct / total_answered if total_answered else 0.0
    }
    return results

def save_results(path, label, results):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["embedding", "group", "correct", "answered", "accuracy"])
        for g, r in results.items():
            w.writerow([label, g, r["correct"], r["answered"], f"{r['accuracy']:.6f}"])

def print_summary(label, results):
    overall = results["_overall_"]
    print(f"\n== {label} ==")
    print(f"Overall: {overall['correct']}/{overall['answered']} = {overall['accuracy']:.4f}")
    for g in REQUIRED_GROUPS:
        r = results.get(g, {"correct": 0, "answered": 0, "accuracy": 0.0})
        print(f"  {g:<30s} {r['correct']:>5d}/{r['answered']:>5d}  acc={r['accuracy']:.4f}")

def antonym_analysis(kv, words, label, topn=10):
    rows = []
    print(f"\n== Part 2.2: Similar words ({label}) ==")
    for w in words:
        rw = resolve(w, kv)
        if rw is None:
            print(f"  '{w}' not in vocabulary")
            continue
        similar = kv.most_similar(rw, topn=topn)
        print(f"\n  Top-{topn} similar to '{w}':")
        for i, (sw, score) in enumerate(similar):
            print(f"    {i+1}. {sw:<20s} {score:.4f}")
            rows.append((w, i+1, sw, score))
    return rows

def save_similar(path, label, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["embedding", "query", "rank", "word", "score"])
        for query, rank, word, score in rows:
            w.writerow([label, query, rank, word, f"{score:.6f}"])

def create_bonus_file(path):
    content = """: profession-workplace
doctor hospital teacher school
doctor hospital chef restaurant
doctor hospital pilot airport
: animal-sound
dog bark cat meow
dog bark cow moo
dog bark lion roar
"""
    with open(path, "w") as f:
        f.write(content)

if __name__ == "__main__":
    analogy_path = "./data/word-test.v1.txt"

    emb1_name = "glove-wiki-gigaword-300"
    emb2_name = "fasttext-wiki-news-subwords-300"

    print(f"Loading {emb1_name}...")
    kv1 = api.load(emb1_name)
    print(f"Loading {emb2_name}...")
    kv2 = api.load(emb2_name)

    print("\nLoading analogy questions...")
    groups = load_analogies(analogy_path)
    for g, qs in groups.items():
        print(f"  {g}: {len(qs)} questions")

    print(f"\nEvaluating {emb1_name}...")
    res1 = evaluate(kv1, groups)
    save_results(f"{out_dir}/analogy_accuracy_emb1.csv", emb1_name, res1)
    print_summary(emb1_name, res1)

    print(f"\nEvaluating {emb2_name}...")
    res2 = evaluate(kv2, groups)
    save_results(f"{out_dir}/analogy_accuracy_emb2.csv", emb2_name, res2)
    print_summary(emb2_name, res2)

    query_words = ["increase", "enter"]
    rows1 = antonym_analysis(kv1, query_words, emb1_name)
    rows2 = antonym_analysis(kv2, query_words, emb2_name)
    save_similar(f"{out_dir}/similar_words_emb1.csv", emb1_name, rows1)
    save_similar(f"{out_dir}/similar_words_emb2.csv", emb2_name, rows2)

    bonus_path = "./data/bonus_analogies.txt"
    create_bonus_file(bonus_path)

    bonus_groups = load_analogies(bonus_path, allowed_groups=None)
    print("\n== Part 2.3: Bonus custom analogies ==")
    for g, qs in bonus_groups.items():
        print(f"  {g}: {len(qs)} questions")

    bonus_res1 = evaluate(kv1, bonus_groups)
    bonus_res2 = evaluate(kv2, bonus_groups)
    save_results(f"{out_dir}/bonus_accuracy_emb1.csv", emb1_name, bonus_res1)
    save_results(f"{out_dir}/bonus_accuracy_emb2.csv", emb2_name, bonus_res2)

    for label, res in [(emb1_name, bonus_res1), (emb2_name, bonus_res2)]:
        overall = res["_overall_"]
        print(f"\n  {label}: {overall['correct']}/{overall['answered']} = {overall['accuracy']:.4f}")
        for g in bonus_groups:
            r = res[g]
            print(f"    {g:<20s} {r['correct']}/{r['answered']}  acc={r['accuracy']:.4f}")

    print(f"\nPart II done.")
    print(f"Wrote: {out_dir}/analogy_accuracy_emb1.csv")
    print(f"Wrote: {out_dir}/analogy_accuracy_emb2.csv")
    print(f"Wrote: {out_dir}/similar_words_emb1.csv")
    print(f"Wrote: {out_dir}/similar_words_emb2.csv")
    print(f"Wrote: {out_dir}/bonus_accuracy_emb1.csv")
    print(f"Wrote: {out_dir}/bonus_accuracy_emb2.csv")
# Tokenizer & Word Embeddings from Scratch

**CS 445 Natural Language Processing · Sabancı University · Seyed Erfan Kahani**

This project builds two core NLP components **from scratch** on the NLTK **Brown corpus** (57,340 sentences, about 1.16M words, 15 genres):

1. A **top-down morphological subword tokenizer**, built without BPE, WordPiece, SentencePiece or any tokenizer library.
2. **Count-based word embeddings**: a co-occurrence matrix, then **PPMI** weighting, then **SVD**.

📓 **Notebook:** [`tokenizer_and_word_embeddings.ipynb`](tokenizer_and_word_embeddings.ipynb). The full code, outputs and a written report for each part are inside.

---

## Part 1 — Custom Tokenizer

**Pipeline:**

| Stage | Design |
|---|---|
| Normalization | Lowercase the text and collapse repeated spaces |
| Pre-tokenization | One regex for emoticons `:)`, emojis 🤗, hashtags `#nlp`, hyphenated or mixed words `gpt-3.5`, dates and decimals, contractions, words and punctuation |
| Special tokens | Digits inside mixed tokens become `#` (`gpt-3.5` → `gpt-#.#`), unseen emojis become `<EMOJI>`, and stop words stay whole |
| Core logic | Words longer than 4 letters are split into **prefix + stem + suffix**, for example `unbelievable` → `un` `##believ` `##able` |
| Vocabulary | 8,000 tokens (minimum frequency 5), plus special tokens, the affixes, and single letters as a fallback |
| OOV handling | Unknown stems fall back to **character pieces** instead of `<UNK>` |
| Decoding | `##` pieces join the previous token, and punctuation attaches without spaces (`hello , world` → `hello, world`) |

**Results on the full Brown corpus:**

| Tokenizer | Vocabulary | Total tokens | Avg. token length | Tokens per sentence | Compression (chars/token) |
|---|---|---|---|---|---|
| Whitespace | 56,057 | 1,161,192 | 4.28 | 20.25 | 5.28 |
| Character-level | 84 | 5,023,221 | 1.00 | 87.60 | 1.22 |
| **MyTokenizer (top-down)** | **7,993** | **1,740,502** | **2.82** | **30.35** | **3.52** |

The tokenizer uses a vocabulary **7× smaller than whitespace tokenization** and produces **2.9× fewer tokens than character-level tokenization**.

![Tokenizer comparison](images/tokenizer_comparison.png)

---

## Part 2 — Count-Based Word Embeddings

| Step | Choice |
|---|---|
| Tokenization | Lowercase alphabetic regex (`\b[a-z]+\b`), keeping whole words for word-level similarity |
| Vocabulary | Minimum frequency 3, plus `<UNK>`: **19,575 words**, **97.3% corpus coverage** |
| Context | Symmetric window of ±2 words, kept within sentence boundaries |
| Weighting | **PPMI**, implemented with NumPy |
| Reduction | **Truncated SVD** to **300 dimensions** |
| Sentences | Mean pooling of word vectors |

**Nearest neighbors (sample):**

| Word | Top neighbors |
|---|---|
| school | schools, college, graduate, university, students |
| city | kansas, county, york, council, town |
| run | walk, ride, bring, get, take |
| happy | sure, busy, worried, glad, tired |
| war | civil, world, camouflage, battle, post |

**Similarity probing:** related pairs average a **cosine similarity of 0.32**, against **0.09** for unrelated pairs. For example, teacher–school scores 0.42 and king–queen 0.38, while school–cloud scores 0.02.

---

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook tokenizer_and_word_embeddings.ipynb
```

The notebook downloads the Brown corpus through NLTK on its first run. Building the 19,575 × 19,575 co-occurrence matrix takes about **1.5 GB of RAM**.

## Repository Structure

```
├── tokenizer_and_word_embeddings.ipynb   # Both parts, with outputs and reports
├── images/tokenizer_comparison.png
├── requirements.txt
└── README.md
```

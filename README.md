# Implementasi Two-Stage Retrieval Reranking: Perbandingan Cross-Encoder dan ColBERT pada Dataset SQuAD 1.1

Repositori ini merupakan kode pendukung skripsi dengan judul **"Implementasi Two-Stage Retrieval Reranking: Perbandingan Cross-Encoder dan ColBERT pada Dataset SQuAD 1.1"**.

## Informasi Skripsi

| | |
|---|---|
| Tahun | 2026 |
| Penulis | _[Nama Penulis]_ |
| Institusi | _[Nama Institusi]_ |
| Dosen Pembimbing | _[Nama Dosen Pembimbing]_ |
| Dosen Penguji 1 | _[Nama Dosen Penguji 1]_ |
| Dosen Penguji 2 | _[Nama Dosen Penguji 2]_ |

## Deskripsi Singkat

Proyek ini membangun sistem **passage retrieval dua tahap** (*two-stage retrieval*) yang mengombinasikan **retriever cepat** dan **reranker neural**. Sistem menerima sebuah pertanyaan, mengambil sejumlah *passage* kandidat menggunakan metode pencocokan leksikal **BM25**, lalu melakukan pemeringkatan ulang (*reranking*) terhadap kandidat tersebut menggunakan model berbasis **BERT** untuk meningkatkan kualitas pemeringkatan.

Dataset yang digunakan adalah **SQuAD v1.1** yang memuat pasangan *context*–*question*–*answer*. Selain menguji pipeline retrieval dasar (BM25), penelitian ini menganalisis pengaruh dua arsitektur reranker, yaitu **Cross-Encoder** dan **ColBERT-lite (Late Interaction)**, terhadap performa pemeringkatan melalui evaluasi metrik *information retrieval* dan analisis efisiensi inferensi.

## Pipeline / Alur Sistem

1. **Persiapan & pra-pemrosesan data** — memuat dataset SQuAD v1.1, melakukan pembersihan teks (normalisasi spasi, validasi *answer span*, *deduplication context*) lalu menyimpan korpus dan *qrels* (mapping *query → positive passage*).
2. **Chunking selektif** — memecah *context* panjang menjadi *passage* berukuran tetap menggunakan strategi *token-based sliding window* (`window=150`, `stride=75`) dengan ambang batas 180 token; *context* pendek tidak di-*chunk*.
3. **Build qrels** — memetakan *char span* jawaban ke *token span* lalu mencocokkan ke *passage* yang tepat dengan dua lapis *fallback* (*token containment* → *string match*).
4. **Stage 1 – BM25 Candidate Generation** — mengindeks seluruh *passage* dengan `BM25Okapi`, lalu mengambil top-20 (train) dan top-50 (valid) kandidat per *query*.
5. **Build training data** — menyusun *pair* (Cross-Encoder) dan *triplet* (ColBERT) menggunakan *hard negative mining* dari kandidat BM25 berperingkat tertinggi yang bukan *positive*.
6. **Training reranker** — melatih dua reranker berbasis `bert-base-uncased`:
    - **Cross-Encoder** — *pointwise scoring* dengan *Binary Cross-Entropy Loss*.
    - **ColBERT-lite** — *late interaction* via *MaxSim* dengan *pairwise Cross-Entropy Loss* (proyeksi `dim=64`, *L2 normalization*).
7. **Stage 2 – Reranking** — memeringkat ulang kandidat BM25 top-50 menggunakan reranker terlatih.
8. **Evaluasi** — mengukur performa dengan **MRR@10** dan **Recall@1/5/10** sebagai metrik utama, dilengkapi pengukuran **latensi inferensi** dan **ukuran model** untuk analisis efisiensi.

## Skenario Eksperimen

Penelitian membandingkan tiga sistem pemeringkatan pada dataset evaluasi yang sama, terdiri atas satu *baseline* dan dua *reranker* neural.

| Sistem | Tahap 1 (Retrieval) | Tahap 2 (Reranking) | Arsitektur |
|---|---|---|---|
| Sistem 1 (Baseline) | BM25 | – | *Lexical matching* |
| Sistem 2 (Cross-Encoder) | BM25 | Cross-Encoder | *Pointwise full interaction* |
| Sistem 3 (ColBERT) | BM25 | ColBERT-lite | *Pairwise late interaction* |

| Komponen | Spesifikasi |
|---|---|
| Dataset | SQuAD v1.1 (`rajpurkar/squad`) |
| *Query* evaluasi | 1000 *query* (sampling acak, *seed*=42) |
| *Backbone* reranker | `bert-base-uncased` |
| *Chunking* | *Token-based*, `window=150`, `stride=75` |
| *Training* | 2 *epoch*, *mixed precision* (FP16), *partial freezing* (2 *layer* teratas pada ColBERT) |
| Lingkungan | Google Colab (Tesla T4 / L4) |

## Struktur Repositori

```
.
├── Two_Stage_Retrieval_Ranking_Cross_Encoder_ColBERT.ipynb    # Notebook utama (end-to-end)
├── README.md
├── requirements.txt
├── .gitignore
├── figures/
│   └── efficiency_comparison.png                              # Visualisasi efisiensi inferensi
└── results/
    ├── output pelatihan/                                      # Log training per epoch
    │   ├── cross_encoder_history.csv
    │   └── colbert_history.csv
    ├── evaluation_metrics.csv                                 # Metrik utama: MRR@10, Recall@k
    ├── full_comparison_metrics.csv                            # Perbandingan lengkap ketiga sistem
    ├── comparison_vs_bm25.csv                                 # Improvement reranker vs BM25
    ├── ce_vs_colbert.csv                                      # Perbandingan head-to-head CE vs ColBERT
    ├── best_model_per_metric.csv                              # Model terbaik per metrik
    ├── final_report_table.csv                                 # Tabel ringkasan untuk laporan
    ├── efficiency_metrics.csv                                 # Latensi & ukuran model
    ├── rank_compare_per_query.xlsx                            # Perbandingan rank per query
    ├── final_conclusion.txt                                   # Ringkasan kesimpulan
    └── HASIL_AKHIR_PENELITIAN.xlsx                            # Rangkuman seluruh hasil (multi-sheet)
```

## Teknologi yang Digunakan

- **Bahasa & lingkungan**: Python, Jupyter Notebook (dikembangkan di Google Colab, GPU Tesla T4 / L4)
- **Retriever (Stage 1)**: `rank_bm25` (`BM25Okapi`)
- **Reranker (Stage 2)**:
    - **Cross-Encoder** — `bert-base-uncased` + *sequence classification head* (`num_labels=1`)
    - **ColBERT-lite** — `bert-base-uncased` + *linear projection* (`dim=64`) + *MaxSim late interaction*
- **Dataset & tokenisasi**: `datasets`, `transformers`, `tokenizers`
- **Training**: `torch`, `torch.amp` (*mixed precision*), `AdamW`, *linear warmup scheduler*
- **Evaluasi**: implementasi mandiri untuk MRR@k & Recall@k
- **Visualisasi & analisis**: `matplotlib`, `pandas`, `openpyxl`
- **Demo interaktif**: `gradio`

## Cara Menjalankan

1. *Clone* repositori ini, lalu buka *notebook* utama.
   ```bash
   git clone https://github.com/[username]/[nama-repo].git
   ```
2. Pasang dependensi yang dibutuhkan (juga tersedia pada sel pertama *notebook*):
   ```bash
   pip install -q transformers datasets rank_bm25 gradio openpyxl
   ```
3. *Restart runtime* setelah instalasi agar library yang baru dapat digunakan.
4. Jalankan *notebook* `Two_Stage_Retrieval_Ranking_Cross_Encoder_ColBERT.ipynb` dari **Section 1** hingga **Section 16** secara berurutan, lalu amati hasil evaluasi pada folder `results/`.

> **Catatan:** Disarankan menjalankan *notebook* pada lingkungan dengan akselerasi **GPU**. Proses *training* Cross-Encoder dan ColBERT membutuhkan ±15–30 menit pada GPU Tesla T4 (tergantung beban *runtime*). Untuk *runtime* yang terbatas, *checkpoint* hasil *training* dapat disimpan ke Google Drive dengan mengaktifkan opsi `USE_GOOGLE_DRIVE = True` pada Section 1.

## Dataset

Dataset berasal dari **SQuAD v1.1** ([`rajpurkar/squad`](https://huggingface.co/datasets/rajpurkar/squad)) yang memuat pasangan *context*–*question*–*answer*. Penelitian ini menggunakan subset *training* (87K pasangan) untuk membentuk *training pair/triplet* reranker, dan subset *validation* (10K pasangan) yang disampel sebanyak 1000 *query* untuk evaluasi pemeringkatan. Dataset dimuat secara otomatis melalui library `datasets` pada Section 2 *notebook*, sehingga tidak perlu di-*download* secara manual.

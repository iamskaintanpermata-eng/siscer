from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
REQUIRED_COLUMNS = [
    "id_chunk",
    "strategi",
    "bagian_asal",
    "jenis_isi",
    "halaman",
    "teks_chunk",
]
TOP_K = 3
SNIPPET_LENGTH = 220


st.set_page_config(
    page_title="Mini Lab Retrieval",
    page_icon="🔍",
    layout="wide",
)


def load_csv_safely(uploaded_file) -> pd.DataFrame:
    """Read uploaded CSV with UTF-8 fallback encodings."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=encoding)
        except UnicodeDecodeError:
            continue
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file)


@st.cache_resource(show_spinner=f"Memuat model {MODEL_NAME}...")
def load_semantic_model():
    """Load and cache the SentenceTransformer embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


@st.cache_data(show_spinner="Menghitung embedding dokumen...")
def compute_corpus_embeddings(texts: tuple[str, ...]) -> np.ndarray:
    """Encode corpus chunks once per unique chunk tuple."""
    model = load_semantic_model()
    return model.encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def build_tfidf_index(texts: list[str]) -> tuple[TfidfVectorizer, np.ndarray]:
    """Build TF-IDF vectorizer and document-term matrix."""
    vectorizer = TfidfVectorizer()
    corpus_matrix = vectorizer.fit_transform(texts)
    return vectorizer, corpus_matrix


def search_keyword(
    query: str,
    texts: list[str],
    df: pd.DataFrame,
    top_k: int = TOP_K,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank chunks using TF-IDF and cosine similarity."""
    vectorizer, corpus_matrix = build_tfidf_index(texts)
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, corpus_matrix).flatten()
    return format_top_results(df, scores, top_k=top_k)


def search_semantic(
    query: str,
    texts: list[str],
    df: pd.DataFrame,
    top_k: int = TOP_K,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank chunks using SentenceTransformer embeddings and cosine similarity."""
    model = load_semantic_model()
    corpus_embeddings = compute_corpus_embeddings(tuple(texts))
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    scores = cosine_similarity(query_embedding, corpus_embeddings).flatten()
    return format_top_results(df, scores, top_k=top_k)


def make_snippet(text: str, max_len: int = SNIPPET_LENGTH) -> str:
    """Create a single-line readable snippet from chunk text."""
    clean_text = " ".join(str(text).split())
    if len(clean_text) <= max_len:
        return clean_text
    return clean_text[: max_len - 3].rstrip() + "..."


def format_top_results(
    df: pd.DataFrame,
    scores: np.ndarray,
    top_k: int = TOP_K,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return top-k summary table and full metadata table."""
    k = min(top_k, len(df))
    top_indices = np.argsort(scores)[::-1][:k]

    summary_rows = []
    detail_rows = []
    for idx in top_indices:
        row = df.iloc[idx]
        clipped_score = float(np.clip(scores[idx], 0.0, 1.0))
        summary_rows.append(
            {
                "ID Chunk": str(row["id_chunk"]),
                "Skor (0-1)": round(clipped_score, 4),
                "Cuplikan Teks": make_snippet(row["teks_chunk"]),
            }
        )
        detail_rows.append(
            {
                "ID Chunk": str(row["id_chunk"]),
                "Skor (0-1)": round(clipped_score, 4),
                "Strategi": str(row["strategi"]),
                "Bagian Asal": str(row["bagian_asal"]),
                "Jenis Isi": str(row["jenis_isi"]),
                "Halaman": str(row["halaman"]),
                "Teks Lengkap": str(row["teks_chunk"]),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def render_results_column(
    title: str,
    summary_df: pd.DataFrame,
    detail_df: pd.DataFrame,
) -> None:
    """Display top-3 table and expandable full details."""
    st.subheader(title)
    st.dataframe(
        summary_df,
        width="stretch",
        hide_index=True,
        column_config={
            "ID Chunk": st.column_config.TextColumn("ID Chunk", width="small"),
            "Skor (0-1)": st.column_config.NumberColumn(
                "Skor (0-1)",
                format="%.4f",
                min_value=0.0,
                max_value=1.0,
                width="small",
            ),
            "Cuplikan Teks": st.column_config.TextColumn(
                "Cuplikan Teks",
                width="large",
            ),
        },
    )

    with st.expander("Lihat detail metadata & teks lengkap"):
        for _, item in detail_df.iterrows():
            st.markdown(
                f"**{item['ID Chunk']}** | Skor: `{item['Skor (0-1)']:.4f}` | "
                f"Strategi: `{item['Strategi']}` | Bagian: `{item['Bagian Asal']}` | "
                f"Jenis: `{item['Jenis Isi']}` | Halaman: `{item['Halaman']}`"
            )
            st.write(item["Teks Lengkap"])
            st.divider()


def main() -> None:
    st.title("Mini Lab Retrieval")
    st.caption(
        "Perbandingan pencarian Keyword (TF-IDF + Cosine Similarity) dan "
        f"Semantic ({MODEL_NAME} + Cosine Similarity)."
    )

    uploaded_file = st.file_uploader(
        "Upload file CSV chunk",
        type=["csv"],
        help="Kolom wajib: id_chunk, strategi, bagian_asal, jenis_isi, halaman, teks_chunk",
    )

    if uploaded_file is None:
        st.info(
            "Silakan upload file CSV dengan kolom: "
            + ", ".join(f"`{col}`" for col in REQUIRED_COLUMNS)
        )
        return

    try:
        df = load_csv_safely(uploaded_file)
    except Exception as exc:
        st.error(f"Gagal membaca file CSV: {exc}")
        return

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        st.error(
            "Format kolom CSV tidak sesuai. Kolom yang hilang: "
            + ", ".join(f"`{col}`" for col in missing_cols)
        )
        return

    df = df.copy()
    df["teks_chunk"] = df["teks_chunk"].fillna("").astype(str)
    df = df[df["teks_chunk"].str.strip() != ""].reset_index(drop=True)

    if df.empty:
        st.warning("File CSV tidak memiliki baris dengan `teks_chunk` yang terisi.")
        return

    strategi_list = ", ".join(sorted(df["strategi"].dropna().astype(str).unique()))
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Jumlah Chunk", len(df))
    col_m2.metric("Strategi", strategi_list or "-")

    with st.expander("Pratinjau Dataset CSV"):
        st.dataframe(df.head(10), width="stretch", hide_index=True)

    with st.form("search_form"):
        query = st.text_input(
            "Masukkan kueri pencarian",
            placeholder="Contoh: Berapa batas suhu trip high airend temperature sensor?",
        )
        submitted = st.form_submit_button("Cari Top 3 Chunk", type="primary")

    if not submitted:
        return

    clean_query = query.strip()
    if not clean_query:
        st.warning("Masukkan teks kueri terlebih dahulu.")
        return

    texts = df["teks_chunk"].tolist()

    kw_summary, kw_detail = search_keyword(clean_query, texts, df, top_k=TOP_K)

    sem_error = None
    sem_summary = pd.DataFrame()
    sem_detail = pd.DataFrame()
    try:
        sem_summary, sem_detail = search_semantic(clean_query, texts, df, top_k=TOP_K)
    except ImportError:
        sem_error = (
            "Library `sentence-transformers` belum terpasang. "
            "Jalankan `pip install -r requirements.txt` terlebih dahulu."
        )
    except Exception as exc:
        sem_error = f"Gagal menjalankan pencarian semantic: {exc}"

    left_col, right_col = st.columns(2)
    with left_col:
        render_results_column(
            "1. Keyword Search (TF-IDF + Cosine Similarity)",
            kw_summary,
            kw_detail,
        )

    with right_col:
        if sem_error:
            st.subheader("2. Semantic Search (SentenceTransformer)")
            st.error(sem_error)
        else:
            render_results_column(
                f"2. Semantic Search ({MODEL_NAME})",
                sem_summary,
                sem_detail,
            )

if __name__ == "__main__":
    main()

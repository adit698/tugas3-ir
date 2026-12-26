import streamlit as st
from ir_core import SearchEngine, load_data

st.set_page_config(page_title="Pencarian Artikel Kesehatan")
st.title("Pencarian Artikel Kesehatan")

@st.cache_resource(show_spinner="Menyiapkan indeks...")
def get_engine():
    return SearchEngine(load_data())

engine = get_engine()
method = st.radio("Metode", ["Semantic", "BM25", "Hybrid"], horizontal=True)
k = st.slider("Jumlah hasil", 5, 20, 5)
query = st.text_input("Query")

if query.strip():
    hasil = engine.search(query, method, k)
    if hasil.empty:
        st.warning("Tidak ada dokumen yang cocok.")
    for r in hasil.itertuples():
        st.subheader(f"{r.rank}. {r.title}")
        st.caption(f"{r.doc_id} | skor {r.score} | {r.url}")
        st.write(r.snippet + "...")

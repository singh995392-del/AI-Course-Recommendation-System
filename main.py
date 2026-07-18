import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Course Recommender", page_icon="🎓", layout="centered")

# ---- Load model artifacts (cached so it only loads once) ----
@st.cache_resource
def load_pipeline():
    tfidf = joblib.load("tfidf.pkl")
    svd = joblib.load("svd.pkl")
    knn = joblib.load("knn_model.pkl")
    courses_df = pd.read_csv("courses.csv")
    return tfidf, svd, knn, courses_df

tfidf, svd, knn, courses_df = load_pipeline()

# ---- Recommendation function ----
def get_recommendations(text, k=10):
    vec = tfidf.transform([text])
    vec_reduced = svd.transform(vec)
    k = min(k, len(courses_df))
    distances, indices = knn.kneighbors(vec_reduced, n_neighbors=k)
    results = courses_df.iloc[indices[0]].copy()
    results["similarity"] = 1 - distances[0]  # cosine distance -> similarity
    return results

# ---- UI ----
st.title("🎓 Course Recommender")
st.write("Describe what you want to learn, and get the closest matching courses.")

user_text = st.text_input(
    "What are you interested in learning?",
    placeholder="e.g. python machine learning and data science"
)

k = st.slider("Number of recommendations", min_value=3, max_value=15, value=10)

if st.button("Recommend", type="primary") or user_text:
    if user_text.strip():
        with st.spinner("Finding courses..."):
            recs = get_recommendations(user_text, k=k)

        st.subheader(f"Top {len(recs)} matches")
        for _, row in recs.iterrows():
            with st.container(border=True):
                st.markdown(f"**{row['course_name']}**")
                st.caption(f"Similarity: {row['similarity']:.2f}")
                about = row["course_about"]
                st.write(about[:280] + ("..." if len(about) > 280 else ""))
    else:
        st.info("Type something above to get recommendations.")

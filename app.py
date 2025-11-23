
import streamlit as st
import pandas as pd
import os
from anime_recommender import AnimeRecommender
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Anime Mind Matcher", page_icon="🧠", layout="wide")

st.markdown("""
    <style>
    .main {background-color: #0e1117; color: #ffffff;}
    h1 {color: #ff4b4b;}
    .stButton>button {width: 100%; background-color: #ff4b4b; color: white;}
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_engine():
    anime_file = "anime-dataset-2023.csv"
    reviews_file = "all_reviews.csv"
    if not os.path.exists(anime_file) or not os.path.exists(reviews_file): return None
    recommender = AnimeRecommender(anime_file, reviews_file)
    recommender.load_data()
    recommender.preprocess_and_merge()
    recommender.perform_clustering(n_clusters=10)
    return recommender

def main():
    st.title("🧠 Semantic Anime Recommender")
    st.markdown("### Powered by Unsupervised Review Clustering")
    
    with st.spinner("Initializing AI Models..."):
        engine = load_engine()

    if engine is None:
        st.error("❌ Dataset files not found! Upload CSVs to same folder.")
        return

    with st.sidebar:
        st.header("Search Options")
        target_anime = st.text_input("Enter Anime Name:", value="Cowboy Bebop")
        top_k = st.slider("Number of Recommendations:", 3, 10, 5)
        if st.button("🔍 Find Matches"): st.session_state['clicked'] = True

    if st.session_state.get('clicked'):
        st.divider()
        try:
            results = engine.recommend(target_anime, top_k=top_k)
            if not results:
                st.warning(f"Could not find data for '{target_anime}'.")
            else:
                st.subheader(f"💎 Top Picks similar to '{target_anime}'")
                cols = st.columns(len(results))
                for idx, rec in enumerate(results):
                    with cols[idx]:
                        st.success(f"{rec['Name']}")
                        st.write(f"**Score:** {rec['Score']}")
                        st.caption(f"*{rec['Genres']}*")
                
                st.divider()
                st.subheader("📊 Cluster Analytics")
                tab1, tab2, tab3 = st.tabs(["Cluster Map", "Score Dist", "Genre Dist"])
                with tab1:
                    try: st.image("cluster_map.png")
                    except: engine.generate_visualizations(); st.image("cluster_map.png")
                with tab2: st.image("score_distribution.png")
                with tab3: st.image("genre_distribution.png")

        except Exception as e:
            st.error(f"Error: {e}")

if __name__ == "__main__":
    main()

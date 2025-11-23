
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

class AnimeRecommender:
    def __init__(self, anime_path, reviews_path):
        self.anime_path = anime_path
        self.reviews_path = reviews_path
        self.anime_df = None
        self.reviews_df = None
        self.merged_df = None
        self.tfidf_matrix = None
        self.clusters = None
        self.model = None
        
    def load_data(self):
        print("[-] Loading Datasets...")
        try:
            self.anime_df = pd.read_csv(self.anime_path)
            self.reviews_df = pd.read_csv(self.reviews_path)
            print(f"    [+] Anime Data Loaded: {self.anime_df.shape}")
            print(f"    [+] Reviews Data Loaded: {self.reviews_df.shape}")
        except FileNotFoundError as e:
            print(f"    [!] Error: File not found. {e}")
            raise
        except Exception as e:
            print(f"    [!] Unexpected error loading data: {e}")
            raise

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'helpfulread more', '', text)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.strip()

    def preprocess_and_merge(self):
        print("[-] Preprocessing Data...")
        if 'the_review' not in self.reviews_df.columns:
            raise ValueError("Column 'the_review' not found in reviews CSV.")
        self.reviews_df['clean_review'] = self.reviews_df['the_review'].apply(self.clean_text)
        review_agg = self.reviews_df.groupby('anime_name')['clean_review'].apply(lambda x: ' '.join(x)).reset_index()
        self.merged_df = pd.merge(self.anime_df, review_agg, left_on='Name', right_on='anime_name', how='inner')
        self.merged_df['Score'] = pd.to_numeric(self.merged_df['Score'], errors='coerce').fillna(0)
        self.merged_df = self.merged_df.dropna(subset=['clean_review'])
        print(f"    [+] Merged and Cleaned Data Shape: {self.merged_df.shape}")
        return self.merged_df

    def perform_clustering(self, n_clusters=10, max_features=2000):
        print("[-] Performing NLP & Clustering...")
        if self.merged_df is None or self.merged_df.empty:
            print("    [!] Error: Data not ready for clustering.")
            return
        vectorizer = TfidfVectorizer(stop_words='english', max_features=max_features, max_df=0.5, min_df=2)
        self.tfidf_matrix = vectorizer.fit_transform(self.merged_df['clean_review'])
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.clusters = self.model.fit_predict(self.tfidf_matrix)
        self.merged_df['cluster'] = self.clusters
        print(f"    [+] Clustered into {n_clusters} groups.")

    def generate_visualizations(self):
        print("[-] Generating Analytics & Visualizations...")
        if self.merged_df is None: return
        try:
            plt.figure(figsize=(12, 6))
            genres = self.anime_df['Genres'].str.split(', ', expand=True).stack().value_counts().head(20)
            sns.barplot(x=genres.values, y=genres.index, palette='viridis')
            plt.title('Top 20 Anime Genres')
            plt.xlabel('Count')
            plt.tight_layout()
            plt.savefig('genre_distribution.png')
            print("    [+] Saved: genre_distribution.png")
        except Exception as e: print(e)

        try:
            plt.figure(figsize=(10, 6))
            if 'Score' in self.merged_df.columns:
                sns.histplot(self.merged_df['Score'], bins=30, kde=True, color='purple')
                plt.title('Distribution of Scores')
                plt.xlabel('Score')
                plt.tight_layout()
                plt.savefig('score_distribution.png')
                print("    [+] Saved: score_distribution.png")
        except Exception as e: print(e)

        try:
            pca = PCA(n_components=2)
            scatter_data = pca.fit_transform(self.tfidf_matrix.toarray())
            plt.figure(figsize=(14, 10))
            scatter_df = pd.DataFrame(scatter_data, columns=['x', 'y'])
            scatter_df['cluster'] = self.merged_df['cluster']
            sns.scatterplot(data=scatter_df, x='x', y='y', hue='cluster', palette='tab10', s=60, alpha=0.7)
            plt.title('Anime Clusters (PCA)')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig('cluster_map.png')
            print("    [+] Saved: cluster_map.png")
        except Exception as e: print(e)

    def recommend(self, anime_name, top_k=5):
        if self.merged_df is None: return []
        anime_row = self.merged_df[self.merged_df['Name'].str.contains(anime_name, case=False, regex=False)]
        if anime_row.empty:
            print(f"Sorry, '{anime_name}' not found.")
            return []
        target_cluster = anime_row.iloc[0]['cluster']
        target_name = anime_row.iloc[0]['Name']
        cluster_peers = self.merged_df[self.merged_df['cluster'] == target_cluster]
        recommendations = cluster_peers[cluster_peers['Name'] != target_name].sort_values(by='Score', ascending=False).head(top_k)
        results = []
        for _, row in recommendations.iterrows():
            results.append({"Name": row['Name'], "Score": row['Score'], "Genres": row['Genres'], "Type": row['Type']})
        return results

if __name__ == "__main__":
    ANIME_FILE = "anime-dataset-2023.csv"
    REVIEWS_FILE = "all_reviews.csv"
    recommender = AnimeRecommender(ANIME_FILE, REVIEWS_FILE)
    recommender.load_data()
    recommender.preprocess_and_merge()
    recommender.perform_clustering()
    recommender.generate_visualizations()
    recommender.recommend("Cowboy Bebop")

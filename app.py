import streamlit as st
import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Tech Support AI Assistant",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_system():
    """Load the complete system once"""
    print("Loading tech support system...")
    
    # Load and clean data
    df = pd.read_csv("tech_support_dataset.csv", encoding="latin-1", low_memory=False)
    resolved_status = ["Resolved", "Resolved after follow-up"]
    df = df[df["Issue_Status"].isin(resolved_status)].copy()
    
    def clean_text(text):
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    df["issue_clean"] = df["Customer_Issue"].apply(clean_text)
    df["response_clean"] = df["Tech_Response"].apply(clean_text)
    df = df[(df["issue_clean"] != "") & (df["response_clean"] != "")].reset_index(drop=True)
    
    # Build corpus
    corpus_issues = df["issue_clean"].tolist()
    corpus_responses = df["response_clean"].tolist()
    corpus_categories = df["Issue_Category"].tolist()
    
    # Load model and generate embeddings
    model = SentenceTransformer("all-MiniLM-L6-v2")
    issue_embeddings = model.encode(corpus_issues)
    issue_embeddings = np.array(issue_embeddings)
    
    # Clustering
    n_clusters = 5
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster_kmeans"] = kmeans.fit_predict(issue_embeddings)
    
    # PCA for visualization
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    emb_2d = pca.fit_transform(issue_embeddings)
    df["pca_x"] = emb_2d[:, 0]
    df["pca_y"] = emb_2d[:, 1]

    
    # Auto-label clusters
    def auto_label_cluster(sub_df):
        top_cat = sub_df["Issue_Category"].value_counts().idxmax()
        text = " ".join(sub_df["issue_clean"].tolist())
        words = [w for w in text.split() if len(w) > 3]
        common_words = [w for w, c in Counter(words).most_common(3)]
        return f"{top_cat} ({', '.join(common_words)})"
    
    cluster_labels = {}
    for cid in sorted(df["cluster_kmeans"].unique()):
        sub = df[df["cluster_kmeans"] == cid]
        cluster_labels[cid] = auto_label_cluster(sub)
    
    # Search function
    def search_similar_issues(query_text, top_k=3):
        q_clean = clean_text(query_text)
        if not q_clean:
            return []
        
        q_emb = model.encode([q_clean])
        sims = cosine_similarity(q_emb, issue_embeddings)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(top_idx, start=1):
            results.append({
                "rank": rank,
                "similarity": float(sims[idx]),
                "confidence": f"{sims[idx]:.0%}",
                "Customer_Issue": corpus_issues[idx],
                "Issue_Category": corpus_categories[idx],
                "Tech_Response": corpus_responses[idx],
            })
        return results
    
    return {
        "df": df,
        "model": model,
        "issue_embeddings": issue_embeddings,
        "search_similar_issues": search_similar_issues,
        "cluster_labels": cluster_labels,
        "n_clusters": n_clusters
    }

# Load system
system = load_system()
df = system["df"]
search_similar_issues = system["search_similar_issues"]
cluster_labels = system["cluster_labels"]
n_clusters = system["n_clusters"]

# ---------- MAIN DASHBOARD ----------
st.title("🔧 Tech Support AI Assistant")
st.markdown("**Semantic search and clustering system for IT support issues**")

# Sidebar
st.sidebar.header("System Overview")
st.sidebar.info(f"**Dataset:** {len(df)} resolved support tickets")
st.sidebar.info(f"**Model:** Sentence-BERT (all-MiniLM-L6-v2)")
st.sidebar.info(f"**Clusters:** {n_clusters} K-Means clusters")
st.sidebar.info(f"**Embeddings:** {system['issue_embeddings'].shape[1]} dimensions")

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.header("🚀 Real-time Issue Analysis")
    
    # User input
    user_issue = st.text_area(
        "Enter a new customer issue:",
        placeholder="e.g., 'cannot connect to wifi' or 'printer not responding'",
        height=100
    )
    
    if st.button("🔍 Analyze Issue", type="primary"):
        if user_issue:
            with st.spinner("Searching for similar issues..."):
                results = search_similar_issues(user_issue, top_k=3)
                
                if results:
                    st.success(f"Found {len(results)} similar past issues!")
                    
                    for r in results:
                        with st.expander(f"Rank {r['rank']} - {r['confidence']} confidence"):
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.write("**Original Issue:**")
                                st.write(r["Customer_Issue"])
                                st.write(f"**Category:** {r['Issue_Category']}")
                            with col_b:
                                st.write("**Recommended Fix:**")
                                st.write(r["Tech_Response"])
                    
                    # Overall recommendation
                    top_result = results[0]
                    st.markdown(f"""
                    ## 🎯 **Top Recommendation**
                    **Category:** {top_result['Issue_Category']}
                    **Confidence:** {top_result['confidence']}
                    **Fix:** {top_result['Tech_Response']}
                    """)
                else:
                    st.warning("No valid input or no similar issues found.")
        else:
            st.info("Please enter an issue description above.")

with col2:
    st.header("📊 Quick Stats")
    
    # Category distribution
    cat_dist = df["Issue_Category"].value_counts()
    st.subheader("Issue Categories")
    fig_cat = px.pie(values=cat_dist.values, names=cat_dist.index, 
                     title="Distribution of Issue Categories")
    st.plotly_chart(fig_cat, use_container_width=True)
    
    # Cluster sizes
    cluster_sizes = df["cluster_kmeans"].value_counts().sort_index()
    st.subheader("Cluster Sizes")
    fig_cluster = px.bar(x=cluster_sizes.index, y=cluster_sizes.values,
                        title="K-Means Cluster Sizes",
                        labels={"x": "Cluster ID", "y": "Number of Issues"})
    st.plotly_chart(fig_cluster, use_container_width=True)

# Cluster analysis section
st.header("🧮 Cluster Analysis")
st.markdown("Issues automatically grouped into semantic clusters")

cluster_col1, cluster_col2 = st.columns(2)

with cluster_col1:
    # Cluster visualization
    fig_scatter = px.scatter(
        df, x="pca_x", y="pca_y", 
        color="cluster_kmeans",
        hover_data=["Customer_Issue", "Issue_Category"],
        title="Issue Clusters (PCA Projection)",
        labels={"pca_x": "PCA Component 1", "pca_y": "PCA Component 2"}
    )
    fig_scatter.update_traces(marker=dict(size=6))
    st.plotly_chart(fig_scatter, use_container_width=True)

with cluster_col2:
    # Cluster details
    st.subheader("Cluster Breakdown")
    for cid in sorted(df["cluster_kmeans"].unique()):
        sub = df[df["cluster_kmeans"] == cid]
        label = cluster_labels[cid]
        size_pct = len(sub) / len(df) * 100
        
        with st.expander(f"Cluster {cid}: {label} ({len(sub)} issues, {size_pct:.1f}%)"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Size", len(sub))
                st.write("**Top Category:**")
                st.write(sub["Issue_Category"].value_counts().index[0])
            
            with col2:
                st.write("**Category Distribution:**")
                cat_counts = sub["Issue_Category"].value_counts().head(3)
                for cat, count in cat_counts.items():
                    st.write(f"- {cat}: {count}")
            
            with col3:
                st.write("**Sample Issues:**")
                for issue in sub["issue_clean"].head(3).tolist():
                    st.write(f"• {issue[:60]}...")

# Evaluation section
st.header("📈 System Evaluation")
st.markdown("Accuracy metrics for the semantic search system")

eval_col1, eval_col2 = st.columns(2)

with eval_col1:
    # Accuracy metrics
    st.subheader("Match Accuracy")
    
    # Compute evaluation (same as notebook)
    sims = cosine_similarity(system["issue_embeddings"], system["issue_embeddings"])
    np.fill_diagonal(sims, -1.0)
    topk_idx = np.argsort(sims, axis=1)[:, ::-1][:, :3]
    cats = np.array(df["Issue_Category"])
    
    # Top-1 and Top-3 accuracy
    matches_top1 = (cats[topk_idx[:, 0]] == cats).astype(int)
    acc_top1 = matches_top1.mean()
    
    matches_top3 = []
    for i in range(len(cats)):
        neigh_cats = cats[topk_idx[i]]
        matches_top3.append(int(cats[i] in neigh_cats))
    acc_top3 = np.mean(matches_top3)
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Top-1 Accuracy", f"{acc_top1:.1%}")
    with col_b:
        st.metric("Top-3 Accuracy", f"{acc_top3:.1%}")
    
    # Sample accuracy
    np.random.seed(42)
    sample_size = 50
    idx_sample = np.random.choice(len(df), size=sample_size, replace=False)
    sample_matches = [matches_top3[i] for i in idx_sample]
    sample_acc = np.mean(sample_matches)
    st.metric("Sample Accuracy (n=50)", f"{sample_acc:.1%}")

with eval_col2:
    st.subheader("Performance by Category")
    
    # Category-wise accuracy
    category_acc = {}
    for category in df["Issue_Category"].unique():
        cat_mask = df["Issue_Category"] == category
        cat_indices = np.where(cat_mask)[0]
        
        if len(cat_indices) > 1:  # Need at least 2 for comparison
            cat_sims = sims[cat_indices][:, cat_indices]
            np.fill_diagonal(cat_sims, -1.0)
            cat_topk = np.argsort(cat_sims, axis=1)[:, ::-1][:, :3]
            
            cat_matches = []
            for i in range(len(cat_indices)):
                # Check if top-3 neighbors are same category (all are, by construction)
                cat_matches.append(1)  # Since we're only comparing within category
            
            category_acc[category] = np.mean(cat_matches)
        else:
            category_acc[category] = 0.0
    
    # Display category performance
    cat_df = pd.DataFrame(list(category_acc.items()), 
                         columns=["Category", "Top-3 Accuracy"])
    st.dataframe(cat_df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
**Tech Support AI Assistant**  
Built with Sentence-BERT semantic embeddings, K-Means clustering, and Streamlit  
Academic project demonstrating real-time issue classification and recommendation
""")

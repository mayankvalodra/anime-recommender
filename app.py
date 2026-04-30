import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches

# 🔐 ADD YOUR API KEY HERE
CLIENT_ID = st.secrets["CLIENT_ID"]

# --------------------------------
# 🎨 PAGE CONFIG
# --------------------------------
st.set_page_config(
    page_title="Anime Recommender",
    page_icon="🎬",
    layout="centered"
)

# --------------------------------
# 🎨 CUSTOM CSS
# --------------------------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
}

.main-title {
    font-size: 40px;
    font-weight: 700;
    text-align: center;
    color: #ffffff;
}

.sub-text {
    text-align: center;
    color: #aaaaaa;
    margin-bottom: 30px;
}

.stTextInput>div>div>input {
    border-radius: 10px;
    padding: 12px;
}

.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 45px;
    font-size: 16px;
    font-weight: bold;
    background-color: #ff4b4b;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# 🏷️ TITLE
# --------------------------------
st.markdown('<p class="main-title">🎬 Anime Recommender</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Find your next favorite anime instantly 🚀</p>', unsafe_allow_html=True)

# --------------------------------
# 🔥 FETCH DATA FROM MAL API (UPDATED)
# --------------------------------
def fetch_anime(query):
    url = "https://api.myanimelist.net/v2/anime"

    headers = {
        "X-MAL-CLIENT-ID": CLIENT_ID
    }

    params = {
        "q": query,
        "limit": 50,
        "fields": "title,mean,genres,main_picture,synopsis,studios,media_type"
    }

    try:
        response = requests.get(url, headers=headers, params=params)
        data = response.json()

        anime_list = []

        for item in data.get("data", []):
            node = item["node"]

            genres = " ".join([g["name"] for g in node.get("genres", [])])
            studios = " ".join([s["name"] for s in node.get("studios", [])])

            anime_list.append({
                "name": node["title"],
                "genre": genres if genres else "",
                "rating": node.get("mean", 0) or 0,
                "image": node.get("main_picture", {}).get("medium", ""),
                "synopsis": node.get("synopsis", ""),
                "studio": studios if studios else "",
                "type": node.get("media_type", "")
            })

        return pd.DataFrame(anime_list)

    except:
        return pd.DataFrame()

# --------------------------------
# 🧠 FUZZY MATCH
# --------------------------------
def find_best_match(anime_input, df):
    names = df['name'].tolist()
    matches = get_close_matches(anime_input, names, n=1, cutoff=0.4)
    return matches[0] if matches else None

# --------------------------------
# 📥 INPUT UI
# --------------------------------
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    anime_input = st.text_input("Enter Anime Name:")
    recommend_btn = st.button("🔥 Recommend")

# --------------------------------
# 🚀 MAIN LOGIC (IMPROVED ML)
# --------------------------------
if recommend_btn:

    if not anime_input:
        st.warning("⚠️ Please enter an anime name")
        st.stop()

    df = fetch_anime(anime_input)

    if df.empty:
        st.error("❌ No data found")
        st.stop()

    st.success("✅ Data Loaded")

    # ---------------- 🔥 FEATURE ENGINEERING ----------------
    df["features"] = (
        df["name"] + " " +
        df["genre"] * 3 + " " +     # weight genres more
        df["studio"] + " " +
        df["type"] + " " +
        df["synopsis"]
    )

    # ---------------- 🧠 TF-IDF MODEL ----------------
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = tfidf.fit_transform(df["features"])

    similarity = cosine_similarity(matrix)

    # ---------------- FIND MATCH ----------------
    anime_name = find_best_match(anime_input, df)

    if not anime_name:
        st.error("❌ Anime not found!")
        st.write("Try:", df['name'].head(5).to_list())
        st.stop()

    st.success(f"✅ Using: {anime_name}")

    selected_anime = df[df["name"] == anime_name].iloc[0]

    if selected_anime["image"]:
        st.image(selected_anime["image"], width=200)

    st.info("🍿 Fetching best recommendations for you...")

    # ---------------- RECOMMEND ----------------
    index = df[df["name"] == anime_name].index[0]
    distances = list(enumerate(similarity[index]))

    sorted_list = sorted(
        distances,
        key=lambda x: (x[1], df.iloc[x[0]]["rating"]),
        reverse=True
    )[1:6]

    st.subheader("🔥 Recommendations")

    for i in sorted_list:
        anime = df.iloc[i[0]]

        col1, col2 = st.columns([1, 2])

        with col1:
            if anime["image"]:
                st.image(anime["image"], width=120)

        with col2:
            st.markdown(f"**{anime['name']}**")
            st.write(f"⭐ Rating: {anime['rating']}")
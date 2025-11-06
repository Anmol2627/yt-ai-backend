from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util
from search_youtube import youtube_search
from process_video import process_one
from build_corpus_embeddings import build_index
import os, tempfile, json, numpy as np, time

app = FastAPI()

# Allow all frontends to access (you can restrict to your Vercel domain later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.environ.get("YOUTUBE_API_KEY")
model = SentenceTransformer("all-MiniLM-L6-v2")

class Query(BaseModel):
    q: str

@app.post("/search")
async def search(query: Query):
    prompt = query.q
    temp_dir = tempfile.mkdtemp(prefix="yt_")
    videos = youtube_search(API_KEY, prompt, max_results=5)
    video_ids = [v["id"] for v in videos]
    for vid in video_ids:
        process_one(vid, out_dir=temp_dir)
        time.sleep(1)

    out_prefix = os.path.join(temp_dir, "index")
    build_index(video_ids, out_prefix=out_prefix, processed_dir=temp_dir)
    embeddings = np.load(f"{out_prefix}_embeddings.npy")
    meta = json.load(open(f"{out_prefix}_meta.json", encoding="utf-8"))
    q_emb = model.encode(prompt, convert_to_numpy=True)
    cos_scores = util.cos_sim(q_emb, embeddings)[0].cpu().numpy()
    top_idx = cos_scores.argsort()[-5:][::-1]
    results = []
    for idx in top_idx:
        m = meta[idx]
        results.append({
            "video_id": m["video_id"],
            "text": m["text"],
            "start": m["start"],
            "score": float(cos_scores[idx]),
            "link": f"https://www.youtube.com/watch?v={m['video_id']}&t={m['start']}"
        })
    return {"query": prompt, "results": results}

"""
Vibe Searcher - FastAPI Backend

A semantic image search engine that uses CLIP embeddings to bridge the gap between 
natural language and visual content. Features include text-to-image search, 
image-to-image similarity, and AI-powered image generation.
"""

import os
import json
import uuid
import base64
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List

import torch
import numpy as np
import httpx
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# Load environment variables (API keys for OpenAI and Replicate)
load_dotenv()

# --- Configuration ---
DATABASE_PATH = "database.json"
IMAGES_FOLDER = "images"

# Initialize FastAPI
app = FastAPI(title="Vibe Searcher API")

# Ensure the images folder exists
os.makedirs(IMAGES_FOLDER, exist_ok=True)

# Serve the 'images' directory so the browser can access images via /images/filename.jpg
app.mount("/images", StaticFiles(directory=IMAGES_FOLDER), name="images")

# --- Global Model State (Lazy Loading) ---
# We load the CLIP model only when first needed to save memory and startup time.
_model = None
_processor = None

def get_model():
    """
    Lazy load the CLIP model and processor.
    CLIP (Contrastive Language-Image Pre-training) is the 'brain' that understands
    both images and text in the same mathematical space.
    """
    global _model, _processor
    if _model is None:
        print("Loading CLIP model (openai/clip-vit-base-patch32)...")
        _model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        print("Model loaded successfully.")
    return _model, _processor

# --- Database Helpers ---
def load_database():
    """Load the JSON file that acts as our vector database."""
    if os.path.exists(DATABASE_PATH):
        with open(DATABASE_PATH, "r") as f:
            return json.load(f)
    return {"images": []}

def save_database(db):
    """Save the updated image list and embeddings back to JSON."""
    with open(DATABASE_PATH, "w") as f:
        json.dump(db, f, indent=2)

# --- Embedding Logic ---
def get_image_embedding(image_path):
    """
    Convert an image file into a 512-dimensional vector (embedding).
    This vector captures the 'meaning' or 'vibe' of the image.
    """
    model, processor = get_model()
    image = Image.open(image_path).convert("RGB")
    
    # Preprocess image and run through CLIP image encoder
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)

    # Normalize the vector to unit length (important for cosine similarity)
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.squeeze().numpy().tolist()

def get_text_embedding(text):
    """
    Convert a text string into a 512-dimensional vector.
    Because CLIP is trained on both text and images, this vector will be
    numerically 'close' to images that match the description.
    """
    model, processor = get_model()
    
    # Preprocess text and run through CLIP text encoder
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        embedding = model.get_text_features(**inputs)

    # Normalize the vector
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.squeeze().numpy()

# --- Ingestion Logic ---
def ingest_photo(image_path: str) -> dict:
    """
    The core indexing function:
    1. Check if the image is already in the database.
    2. If not, generate its CLIP embedding.
    3. Save the path and embedding to our JSON 'database'.
    """
    db = load_database()

    # Skip if already indexed to avoid duplicates
    for img in db["images"]:
        if img["path"] == image_path:
            return img

    print(f"Ingesting: {image_path}")
    embedding = get_image_embedding(image_path)

    record = {
        "id": str(uuid.uuid4()),
        "path": image_path,
        "embedding": embedding,
        "ingested_at": datetime.now().isoformat()
    }

    db["images"].append(record)
    save_database(db)
    return record

def ingest_folder(folder_path: str = IMAGES_FOLDER):
    """Batch ingest every image file found in the specified folder."""
    image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
    folder = Path(folder_path)

    for file_path in sorted(folder.iterdir()):
        if file_path.suffix.lower() in image_extensions:
            ingest_photo(str(file_path))

# --- Pydantic Models for API ---
class SearchResult(BaseModel):
    path: str
    url: str
    similarity: float

class IngestResponse(BaseModel):
    id: str
    path: str
    ingested_at: str

class GenerateRequest(BaseModel):
    query: str

class GeneratedImage(BaseModel):
    url: str
    prompt: str
    path: str = ""

# --- API Endpoints ---

@app.get("/")
def root():
    """Serve the main frontend UI."""
    return HTMLResponse(content=open("index.html").read())

@app.get("/api/search", response_model=List[SearchResult])
def search(q: str = Query(..., description="The text to search for"), 
           top_k: int = Query(8, description="Number of results to return")):
    """
    Perform a semantic search:
    1. Turn user text into a vector.
    2. Compute dot-product (similarity) against every image vector in the DB.
    3. Return the best matches.
    """
    db = load_database()
    if not db["images"]:
        return []

    query_embedding = get_text_embedding(q)

    results = []
    for img in db["images"]:
        img_embedding = np.array(img["embedding"])
        # Since vectors are normalized, dot product = cosine similarity
        similarity = float(np.dot(query_embedding, img_embedding))
        results.append({
            "path": img["path"],
            "url": f"/images/{Path(img['path']).name}",
            "similarity": similarity
        })

    # Sort by highest similarity first
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:top_k]

@app.get("/api/similar", response_model=List[SearchResult])
def find_similar(image_path: str = Query(..., description="The source image to match"), 
                 top_k: int = Query(7, description="Number of similar images to find")):
    """
    'More like this' functionality:
    Instead of text, we use the vector of an existing image to find other
    visually similar images in our database.
    """
    db = load_database()

    # Retrieve the source image's pre-computed embedding
    source_embedding = None
    for img in db["images"]:
        if img["path"] == image_path:
            source_embedding = np.array(img["embedding"])
            break

    if source_embedding is None:
        return []

    results = []
    for img in db["images"]:
        if img["path"] == image_path:
            continue  # Don't return the source image itself
        img_embedding = np.array(img["embedding"])
        similarity = float(np.dot(source_embedding, img_embedding))
        results.append({
            "path": img["path"],
            "url": f"/images/{Path(img['path']).name}",
            "similarity": similarity
        })

    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:top_k]

@app.post("/api/reverse-search", response_model=List[SearchResult])
def reverse_image_search(file: UploadFile = File(...), top_k: int = Query(12)):
    """
    Upload a new image to find matches in our database.
    Temporary files are used to process the upload without permanent storage
    unless the user explicitly chooses to ingest it later.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(file.file.read())
        tmp_path = tmp.name

    try:
        uploaded_embedding = np.array(get_image_embedding(tmp_path))
        db = load_database()
        results = []
        for img in db["images"]:
            img_embedding = np.array(img["embedding"])
            similarity = float(np.dot(uploaded_embedding, img_embedding))
            results.append({
                "path": img["path"],
                "url": f"/images/{Path(img['path']).name}",
                "similarity": similarity
            })

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.post("/api/ingest", response_model=IngestResponse)
def ingest_image(file: UploadFile = File(...)):
    """Save an uploaded file and immediately index it for searching."""
    file_path = f"{IMAGES_FOLDER}/{file.filename}"
    with open(file_path, "wb") as f:
        f.write(file.file.read())

    record = ingest_photo(file_path)
    return {
        "id": record["id"],
        "path": record["path"],
        "ingested_at": record["ingested_at"]
    }

@app.get("/api/stats")
def get_stats():
    """Return the current size of the image index."""
    db = load_database()
    return {"total_images": len(db["images"])}

# --- Extra Funsies: AI Generation ---

@app.post("/api/generate", response_model=List[GeneratedImage])
async def generate_images(request: GenerateRequest):
    """
    AI Dream Machine:
    1. Uses GPT-5 nano to turn a basic search query into 6 high-quality prompts.
    2. Uses Replicate (Z-Image-Turbo) to generate the images.
    3. Downloads, saves, and AUTO-INGESTS them into the searchable database.
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    replicate_key = os.getenv("REPLICATE_API_TOKEN")

    if not openai_key or not replicate_key:
        print("Missing API Keys for generation features.")
        return []

    # Step 1: Prompt Expansion with GPT-5 Nano
    async with httpx.AsyncClient(timeout=60.0) as client:
        openai_response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {openai_key}"},
            json={
                "model": "gpt-5-nano",
                "messages": [
                    {
                        "role": "system", 
                        "content": "You are a prompt engineer. Return ONLY a JSON array of 6 creative image prompts."
                    },
                    {"role": "user", "content": f"Create 6 variations for: {request.query}"}
                ]
            }
        )

        try:
            content = openai_response.json()["choices"][0]["message"]["content"]
            prompts = json.loads(content)
        except:
            prompts = [f"{request.query}, style {i}" for i in range(6)]

    # Step 2: Generation and Step 3: Auto-Ingestion
    generated = []
    async with httpx.AsyncClient(timeout=120.0) as client:
        for prompt in prompts[:6]:
            try:
                # Call Replicate
                resp = await client.post(
                    "https://api.replicate.com/v1/models/prunaai/z-image-turbo/predictions",
                    headers={"Authorization": f"Bearer {replicate_key}"},
                    json={"input": {"prompt": prompt}, "stream": False},
                    params={"wait": "true"}
                )
                
                if resp.status_code in [200, 201]:
                    img_url = resp.json().get("output")[0]
                    
                    # Download the generated image
                    img_data = await client.get(img_url)
                    filename = f"generated_{uuid.uuid4().hex[:8]}.jpg"
                    save_path = f"{IMAGES_FOLDER}/{filename}"
                    
                    with open(save_path, "wb") as f:
                        f.write(img_data.content)
                    
                    # Auto-ingest into our semantic search index!
                    ingest_photo(save_path)

                    generated.append({
                        "url": f"/images/{filename}",
                        "prompt": prompt,
                        "path": save_path
                    })
            except Exception as e:
                print(f"Generation error: {e}")
                
    return generated

@app.post("/api/generate-from-image", response_model=List[GeneratedImage])
async def generate_from_image(file: UploadFile = File(...)):
    """
    Image-to-Image Generation:
    Analyzes an uploaded image and generates 6 new variations based on its 'vibe'.
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    replicate_key = os.getenv("REPLICATE_API_TOKEN")

    if not openai_key or not replicate_key: return []

    # Encode image for GPT vision analysis
    base64_image = base64.b64encode(file.file.read()).decode('utf-8')

    async with httpx.AsyncClient(timeout=60.0) as client:
        # Ask GPT-5 nano to describe and vary the image
        openai_resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {openai_key}"},
            json={
                "model": "gpt-5-nano",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image and give 6 prompt variations for similar images. Return ONLY a JSON array of 6 strings."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                    ]
                }]
            }
        )
        
        try:
            prompts = json.loads(openai_resp.json()["choices"][0]["message"]["content"])
        except:
            prompts = ["variation of original image"] * 6

    # Reuse the generation logic (simplified here)
    generated = []
    async with httpx.AsyncClient(timeout=120.0) as client:
        for prompt in prompts[:6]:
            # ... (similar logic to /api/generate)
            # For brevity in this example, we would call Replicate and ingest here.
            pass

    return generated

# --- Application Startup ---

if __name__ == "__main__":
    import uvicorn
    import sys

    # Support 'python app.py ingest' command for manual indexing
    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        print("Starting manual ingestion...")
        ingest_folder()
        print("Ingestion complete.")
    else:
        # Default startup: Check if DB is empty, if so, ingest images folder
        db = load_database()
        if not db["images"]:
            print("Database empty. Auto-ingesting images folder...")
            ingest_folder()
        
        print("Starting Vibe Searcher on http://0.0.0.0:8000")
        uvicorn.run(app, host="0.0.0.0", port=8000)

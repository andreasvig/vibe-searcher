# Vibe Searcher: Semantic Image Search

A high-performance, low-latency semantic image search engine that allows you to find images using natural language "vibes" rather than just tags. This was built as a response to the 60-minute coding challenge.

## 🚀 The Solution

This application transforms a local folder of images into a searchable semantic database. It uses OpenAI's CLIP (Contrastive Language-Image Pre-training) to bridge the gap between text and visuals, allowing for complex queries like "a moody rainy day in Tokyo" or "minimalist desk setup" to return relevant results instantly.

### Why this works:
- **Low Latency**: Image embeddings are pre-computed and stored in a local JSON "database". Search involves only a single text-encoding pass (~50ms) and a simple vector dot-product.
- **Cheap & Private**: Uses local CPU/GPU for inference (CLIP) and local storage for images. No expensive API calls are required for core search functionality.
- **Simple UI**: A sleek, dark-mode interface designed for speed and "vibe" discovery.

## 🏗️ Architecture & Flow

```mermaid
graph TD
    subgraph Ingestion_Phase
        A[Local Image Folder] --> B[CLIP Image Encoder]
        B --> C[database.json - Embeddings]
    end

    subgraph Search_Phase
        D[User Text Query] --> E[CLIP Text Encoder]
        E --> F[Vector Similarity Search]
        C --> F
        F --> G[Top-K Results Displayed]
    end
```

### Flow Diagram (ASCII)
```
┌─────────────────────────────────────────────────────────────────┐
│                         SYSTEM PIPELINE                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌──────────┐     ┌──────────────┐     ┌──────────────────┐   │
│   │  Images  │────▶│ CLIP Encoder │────▶│  database.json   │   │
│   │ (Folder) │     │   (Image)    │     │  (Embeddings)    │   │
│   └──────────┘     └──────────────┘     └────────┬─────────┘   │
│                                                  │              │
│   ┌──────────┐     ┌──────────────┐              │              │
│   │  Query   │────▶│ CLIP Encoder │──────────────┤              │
│   │  (Text)  │     │   (Text)     │              │              │
│   └──────────┘     └──────────────┘              ▼              │
│                                         ┌──────────────────┐   │
│                                         │ Cosine Similarity │   │
│                                         └────────┬─────────┘   │
│                                                  │              │
│                                                  ▼              │
│                                         ┌──────────────────┐   │
│                                         │   Top-K Results   │   │
│                                         └──────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 🛠️ Usage Guidelines

### 1. Setup Environment
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Keys (Optional for "Extra Funsies")
Create a `.env` file with:
```
OPENAI_API_KEY=your_key
REPLICATE_API_TOKEN=your_token
```

### 3. Add Images
Place your `.jpg`, `.png`, or `.webp` files into the `images/` folder.

### 4. Run the App
```bash
python app.py
```
Visit `http://localhost:8000`. On first run, the system will automatically "ingest" and embed all images in the folder.

## ❓ Core Q&A

**Q: Why CLIP for semantic search?**
A: CLIP was trained on 400M image-text pairs. Unlike traditional tagging, it understands the *relationship* between concepts (e.g., it knows "happiness" might look like a sunny field or a smiling person without being told).

**Q: How is image serving kept low-latency?**
A: We use FastAPI's `StaticFiles` mount for direct filesystem serving. Since all embeddings are in-memory (loaded from `database.json`), the search itself is nearly instantaneous.

**Q: How do we handle scaling?**
A: For thousands of images, the current JSON/NumPy approach is perfect. For *millions*, we would swap the simple dot-product for a Vector DB like FAISS, Pinecone, or Weaviate.

**Q: Is it expensive?**
A: No. The core search is free and runs locally. Only the optional "Extra Funsies" (AI Generation) use external APIs.

---

## ✨ Extra Funsies (Bonus Features)

Beyond simple search, this prototype includes several "vibe-enhancing" features:

1.  **Reverse Image Search ("More Like This")**: Found an image you like? Click "More Like This" to use that image's embedding as the search query to find its visual siblings.
2.  **GPT-5 Nano Prompt Expansion**: When you click "Generate", our system sends your simple query to GPT-5 nano, which acts as a prompt engineer to create 6 creative, detailed variations.
3.  **Z-Image-Turbo Generation**: We use Replicate's lightning-fast Z-Image-Turbo model to generate 6 new images on-the-fly.
4.  **Auto-Indexing**: Any image you generate or upload via the "Ingest" tab is automatically embedded and added to your permanent local collection, making your search engine smarter over time.
5.  **Shimmer Skeletons**: Modern UI feedback with animated placeholders while AI is "dreaming" up your new images.

## 📁 File Structure
```
├── app.py              # FastAPI backend (CLIP + Generation Logic)
├── index.html          # Vanilla JS Frontend (Sleek Dark Mode)
├── database.json       # Mock Database (Vector Cache)
├── images/             # Local "Blob Storage"
└── requirements.txt    # Project Dependencies
```

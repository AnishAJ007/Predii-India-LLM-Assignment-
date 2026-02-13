import logging
import sys
import io
import os
import json
import re
from typing import List, Tuple, Dict, Optional
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Force UTF-8 encoding for stdout/stderr on Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from dotenv import load_dotenv
import requests
import chromadb
from chromadb.utils import embedding_functions

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None
    logger.warning("PyMuPDF (fitz) not installed. PDF support will be unavailable.")

# Load environment variables
load_dotenv()

def load_text(path: str) -> str:
    """Load text from PDF or text file using PyMuPDF for PDFs"""
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path_obj.suffix.lower() == '.pdf':
        if fitz is None:
            raise ImportError("PyMuPDF (fitz) not installed. Install with: pip install pymupdf")
        try:
            doc = fitz.open(path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text
        except Exception as e:
            logger.error(f"Error reading PDF {path}: {e}")
            raise
    else:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error reading text file {path}: {e}")
            raise

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks"""
    if not text:
        return []
    
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

def build_vector_index(chunks: List[str], collection_name: str = "vehicle_specs", persist_dir: str = "./chroma_db") -> chromadb.Collection:
    """Build ChromaDB vector index with sentence-transformer embeddings"""
    logger.info(f"Building ChromaDB index for {len(chunks)} chunks...")
    
    try:
        client = chromadb.PersistentClient(path=persist_dir)
        embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        try:
            collection = client.get_collection(
                name=collection_name,
                embedding_function=embedding_function
            )
            logger.info(f"Loaded existing collection '{collection_name}' with {collection.count()} documents")
        except Exception:
            collection = client.create_collection(
                name=collection_name,
                embedding_function=embedding_function,
                metadata={"hnsw:space": "cosine"}
            )
            
            # Add documents in batches to avoid issues with large payloads
            batch_size = 5000
            for i in range(0, len(chunks), batch_size):
                batch_chunks = chunks[i:i+batch_size]
                ids = [f"chunk_{j}" for j in range(i, i + len(batch_chunks))]
                collection.add(
                    documents=batch_chunks,
                    ids=ids
                )
            logger.info(f"Created new collection '{collection_name}' with {len(chunks)} documents")
        
        return collection
    except Exception as e:
        logger.error(f"Error building vector index: {e}")
        raise

def retrieve(query: str, collection: chromadb.Collection, top_k: int = 5) -> List[Tuple[float, str]]:
    """Retrieve relevant chunks using ChromaDB query"""
    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k
        )
        
        retrieved = []
        if results['distances'] and results['documents']:
            for distance, doc in zip(results['distances'][0], results['documents'][0]):
                similarity = 1 - distance
                retrieved.append((similarity, doc))
        
        return retrieved
    except Exception as e:
        logger.error(f"Error retrieving documents: {e}")
        return []

def extract_specs_with_llm(chunks: List[str], query: str) -> List[Dict]:
    """Extract specifications using OpenRouter LLM"""
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key:
        logger.error("OPENROUTER_API_KEY not found in environment variables")
        return []
    
    # Context window: use all chunks provided (up to 20 to be safe, though 15 is default top_k)
    context = "\n\n---\n\n".join(chunks[:20])
    
    prompt = f"""Extract vehicle specifications from the provided service manual text based on the query.

Query: {query}

Context:
{context}

Instructions:
1. Identify specific technical specifications like torque values, fluid capacities, dimensions, part numbers, etc.
2. Return ONLY a valid JSON array. Do not include markdown code blocks or explanation text.
3. Each item in the array must have: 'component', 'spec_type', 'value', 'unit'.
4. If the unit is not specified, use an empty string.

Example Output format:
[
  {{
    "component": "Brake Caliper Bolt",
    "spec_type": "Torque",
    "value": "35",
    "unit": "Nm"
  }}
]

If no relevant specifications are found in the context, return an empty array [].
"""
    
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {openrouter_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/predii/vehicle-specs-extractor",
            },
            json={
                "model": "openai/gpt-oss-120b:free", # User requested model
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant that extracts structured data from technical documents. You output only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.0
            },
            timeout=45
        )
        
        if response.status_code == 200:
            result = response.json()
            content = result['choices'][0]['message']['content'].strip()
            
            # Remove markdown code blocks if present
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            
            content = content.strip()
            
            try:
                specs = json.loads(content)
                if isinstance(specs, list):
                    return specs
                else:
                    logger.warning(f"LLM returned invalid JSON structure (not a list): {content[:100]}...")
                    return []
            except json.JSONDecodeError:
                logger.error(f"Failed to parse JSON from LLM response: {content[:100]}...")
                return []
        else:
            logger.error(f"OpenRouter API error: {response.status_code} - {response.text}")
            return []
    except Exception as e:
        logger.error(f"Error calling LLM API: {e}")
        return []

def extract_for_query(
    input_path: str, 
    query: str, 
    chunk_size: int = 1000,
    top_k: int = 15,
    collection: Optional[chromadb.Collection] = None,
    collection_name: str = "vehicle_specs"
) -> Dict:
    """Main extraction pipeline"""
    logger.info("="*60)
    logger.info(f"Processing: {input_path}")
    logger.info(f"Query: {query}")
    logger.info("="*60)
    
    try:
        if collection is None:
            logger.info("Step 1: Loading text...")
            text = load_text(input_path)
            logger.info(f"Loaded {len(text)} characters")
            
            logger.info("Step 2: Chunking text...")
            chunks = chunk_text(text, chunk_size=chunk_size)
            logger.info(f"Created {len(chunks)} chunks")
            
            logger.info("Step 3: Building Vector Index...")
            collection = build_vector_index(chunks, collection_name=collection_name)
        else:
            logger.info("Using existing collection")
        
        logger.info("Step 4: Retrieving chunks...")
        retrieved = retrieve(query, collection, top_k=top_k)
        retrieved_texts = [c for s, c in retrieved]
        logger.info(f"Retrieved {len(retrieved)} chunks")
        
        logger.info("Step 5: LLM Extraction...")
        specs = extract_specs_with_llm(retrieved_texts, query)
        logger.info(f"Extracted {len(specs)} specifications")
        
        return {
            "query": query,
            "retrieved": retrieved,
            "extracted_specs": specs,
            "collection": collection
        }
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise

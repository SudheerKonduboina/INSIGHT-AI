import os
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import re
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer

load_dotenv()

# --- VECTOR EMBEDDING RAG KNOWLEDGE BASE ---
KNOWLEDGE_BASE_CHUNKS = []
KNOWLEDGE_BASE_EMBEDDINGS = []
embedding_model = None

def initialize_embedding_model():
    """Loads the sentence-transformer model."""
    global embedding_model
    try:
        print("Initializing embedding model... (This may take a moment)")
        model_name = 'all-MiniLM-L6-v2'
        embedding_model = SentenceTransformer(model_name)
        print("Embedding model initialized successfully.")
    except Exception as e:
        print(f"Error initializing embedding model: {e}")
        embedding_model = None

def load_and_embed_pdfs(directory='knowledge_base_pdfs'):
    """
    Loads text from PDFs, chunks it, and generates vector embeddings for each chunk.
    """
    global KNOWLEDGE_BASE_CHUNKS, KNOWLEDGE_BASE_EMBEDDINGS
    if not embedding_model:
        print("Embedding model not available. Cannot process PDFs.")
        return

    KNOWLEDGE_BASE_CHUNKS = []
    
    if not os.path.exists(directory):
        print(f"Warning: Directory '{directory}' not found. Knowledge base is empty.")
        return

    print("Loading and processing PDFs...")
    for filename in os.listdir(directory):
        if filename.lower().endswith('.pdf'):
            try:
                file_path = os.path.join(directory, filename)
                doc = fitz.open(file_path)
                full_text = "".join(page.get_text() for page in doc)
                doc.close()

                clean_text = re.sub(r'\s+', ' ', full_text).strip()
                sentences = re.split(r'(?<=[.?!])\s+', clean_text)
                
                chunk_size = 5
                overlap = 2
                
                for i in range(0, len(sentences), chunk_size - overlap):
                    chunk = " ".join(sentences[i:i + chunk_size])
                    if chunk:
                        KNOWLEDGE_BASE_CHUNKS.append(chunk)

                print(f"-> Processed '{filename}'.")
            except Exception as e:
                print(f"Error processing PDF file '{filename}': {e}")
    
    if KNOWLEDGE_BASE_CHUNKS:
        print(f"Generated {len(KNOWLEDGE_BASE_CHUNKS)} text chunks.")
        print("Creating vector embeddings for all chunks...")
        KNOWLEDGE_BASE_EMBEDDINGS = embedding_model.encode(KNOWLEDGE_BASE_CHUNKS, show_progress_bar=True)
        print("Embeddings created successfully.")
    else:
        print("Knowledge base is empty.")

def retrieve_semantic_info(query, top_k=3):
    """
    Finds the most semantically similar chunks to the query using vector embeddings.
    """
    if not embedding_model or len(KNOWLEDGE_BASE_EMBEDDINGS) == 0:
        return ""

    query_embedding = embedding_model.encode(query)
    
    cos_scores = np.dot(KNOWLEDGE_BASE_EMBEDDINGS, query_embedding) / (np.linalg.norm(KNOWLEDGE_BASE_EMBEDDINGS, axis=1) * np.linalg.norm(query_embedding))
    
    # Check if the top score is above a certain relevance threshold
    if np.max(cos_scores) < 0.4: # You can tune this threshold
        return "" # Return nothing if no chunk is relevant enough

    top_k_indices = np.argsort(cos_scores)[-top_k:][::-1]
    
    relevant_chunks = [KNOWLEDGE_BASE_CHUNKS[idx] for idx in top_k_indices]
    
    return "\n\n---\n\n".join(relevant_chunks)
# --- END RAG SETUP ---

app = Flask(__name__)
CORS(app)

@app.route('/api/get_response', methods=['POST'])
def get_ai_response():
    data = request.get_json()
    symptoms = data.get('symptoms')
    if not symptoms:
        return jsonify({'error': 'No symptoms provided'}), 400

    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        return jsonify({'error': 'API key not configured'}), 500

    retrieved_context = retrieve_semantic_info(symptoms)

    print(f"\n--- Retrieved Context for Query: '{symptoms}' ---")
    print(retrieved_context[:500] + "..." if retrieved_context else "No relevant context found.")
    print("--------------------------------------\n")

    # --- NEW: FLEXIBLE PROMPT LOGIC ---
    if retrieved_context.strip():
        # If context is found, instruct the AI to use it as a primary source.
        system_prompt = f"""
            You are INsight AI, a helpful and knowledgeable medical AI assistant.
            Your primary goal is to answer the user's question using the specialized medical context provided below.
            Base your answer primarily on this context. If needed, you can use your general knowledge to elaborate or provide additional helpful information, but always prioritize the provided text.
            Start your answer by referencing the knowledge base, for example: "Based on the provided documents..."

            --- CONTEXT FROM MEDICAL PDFs ---
            {retrieved_context}
            --- END OF CONTEXT ---

            User Query: "{symptoms}"
        """
    else:
        # If no context is found, instruct the AI to use its general knowledge.
        system_prompt = f"""
            You are INsight AI, a helpful and knowledgeable medical AI assistant.
            You could not find specific information about the user's query in your specialized documents, so you will answer using your general knowledge.
            Provide a helpful, conversational, and informative response.

            User Query: "{symptoms}"
        """
    
    final_prompt = f"{system_prompt}\n\nIMPORTANT: Always end your entire response with a clear disclaimer on a new line: 'Please remember, I am an AI assistant and not a medical professional. Consult a doctor for medical advice.'"

    api_url = f'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key={api_key}'
    payload = {
        "contents": [{"parts": [{"text": final_prompt}]}]
        # Using a single prompt now instead of system instruction for better control
    }

    try:
        response = requests.post(api_url, json=payload)
        response.raise_for_status()
        result = response.json()
        text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text')
        if text:
            return jsonify({'response': text})
        else:
            return jsonify({'error': 'Failed to get a valid response from the AI.'}), 500
    except Exception as e:
        return jsonify({'error': f'An unexpected error occurred: {e}'}), 500

if __name__ == '__main__':
    initialize_embedding_model()
    load_and_embed_pdfs()
    app.run(port=5000, debug=True)


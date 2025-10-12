import os
import requests
import json 
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import re
import uuid 
import fitz # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

# --- VECTOR EMBEDDING RAG KNOWLEDGE BASE ---
KNOWLEDGE_BASE_CHUNKS = []
KNOWLEDGE_BASE_EMBEDDINGS = []
embedding_model = None

def initialize_embedding_model():
    global embedding_model
    try:
        print("Initializing embedding model... (This may take a moment)")
        model_name = 'all-MiniLM-L6-v2'
        embedding_model = SentenceTransformer(model_name)
        print("Embedding model initialized successfully.")
    except Exception as e:
        print(f"Error initializing embedding model: {e}")
        embedding_model = None

def load_and_embed_knowledge(directory='knowledge_base_pdfs'):
    global KNOWLEDGE_BASE_CHUNKS, KNOWLEDGE_BASE_EMBEDDINGS
    if not embedding_model:
        print("Embedding model not available. Cannot process knowledge base.")
        return

    KNOWLEDGE_BASE_CHUNKS = []
    
    if not os.path.exists(directory):
        print(f"Warning: Directory '{directory}' not found. Knowledge base is empty.")
        return

    print("Loading and processing knowledge files...")
    
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        full_text = ""
        
        try:
            if filename.lower().endswith('.pdf'):
                doc = fitz.open(file_path)
                full_text = "".join(page.get_text() for page in doc)
                doc.close()
                print(f"-> Processed PDF '{filename}'.")
            
            elif filename.lower().endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    full_text = f.read()
                print(f"-> Processed TXT '{filename}'.")
            
            if full_text:
                clean_text = re.sub(r'\s+', ' ', full_text).strip()
                sentences = re.split(r'(?<=[.?!])\s+', clean_text)
                
                chunk_size = 5
                overlap = 2
                
                for i in range(0, len(sentences), chunk_size - overlap):
                    chunk = " ".join(sentences[i:i + chunk_size])
                    if chunk:
                        KNOWLEDGE_BASE_CHUNKS.append(chunk)

        except Exception as e:
            print(f"Error processing file '{filename}': {e}")
    
    if KNOWLEDGE_BASE_CHUNKS:
        print(f"Generated {len(KNOWLEDGE_BASE_CHUNKS)} text chunks.")
        print("Creating vector embeddings for all chunks...")
        KNOWLEDGE_BASE_EMBEDDINGS = embedding_model.encode(KNOWLEDGE_BASE_CHUNKS, show_progress_bar=False) 
        print("Embeddings created successfully.")
    else:
        print("Knowledge base is empty.")

def retrieve_semantic_info(query, top_k=3):
    if not embedding_model or len(KNOWLEDGE_BASE_EMBEDDINGS) == 0:
        return ""

    query_embedding = embedding_model.encode(query)
    cos_scores = np.dot(KNOWLEDGE_BASE_EMBEDDINGS, query_embedding) / (np.linalg.norm(KNOWLEDGE_BASE_EMBEDDINGS, axis=1) * np.linalg.norm(query_embedding))
    
    if np.max(cos_scores) < 0.4:
        return "" 

    top_k_indices = np.argsort(cos_scores)[-top_k:][::-1]
    relevant_chunks = [KNOWLEDGE_BASE_CHUNKS[idx] for idx in top_k_indices]
    
    return "\n\n---\n\n".join(relevant_chunks)

# --- END RAG SETUP ---

app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

@app.route('/api/get_response', methods=['POST'])
def get_ai_response():
    data = request.get_json()
    symptoms = data.get('symptoms', '').strip()
    if not symptoms:
        return jsonify({"error": "Symptoms cannot be empty."}), 400

    # Simple semantic retrieval logic
    semantic_info = retrieve_semantic_info(symptoms)
    
    # Mock logic to decide if appointment is needed
    needs_appointment = False
    serious_keywords = ['chest pain', 'severe headache', 'shortness of breath', 'fainting', 'bleeding']
    for kw in serious_keywords:
        if kw.lower() in symptoms.lower():
            needs_appointment = True
            break

    response_text = semantic_info if semantic_info else f"I have analyzed your symptoms: '{symptoms}'. Please consult a doctor if necessary."
    
    return jsonify({
        "response": response_text,
        "needs_appointment": needs_appointment
    })

@app.route('/api/book_appointment', methods=['POST'])
def book_appointment():
    data = request.get_json()
    booking_id = str(uuid.uuid4())[:8]
    return jsonify({
        "success": True,
        "message": f"Appointment booked successfully with ID {booking_id}.",
        "booking_id": booking_id
    })

if __name__ == '__main__':
    initialize_embedding_model()
    load_and_embed_knowledge() 
    app.run(port=5000, debug=True)

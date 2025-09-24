import streamlit as st
import os
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from google import generativeai as genai
import asyncio

# Configure API key from environment variable
load_dotenv()
genai.configure(api_key=os.getenv("Google_api_key"))

# Load the Sentence Transformer model for embeddings
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Asynchronous function to handle the generation of responses
try:
    asyncio.get_running_loop() # Check if an event loop is already running
except RuntimeError: # If no event loop is running, create a new one
    asyncio.set_event_loop(asyncio.new_event_loop()) # Ensure an event loop is set

# Function to read PDF files and extract text
def get_pdf_text(file): # This function reads PDF files and extracts text from them
    text = "" 
    for pdf in file: # Loop through each PDF file in the provided list
        pdfreader = PdfReader(pdf) # Create a PdfReader object to read the PDF file
        # Extract text from each page of the PDF
        for page in pdfreader.pages:
            text += page.extract_text() or ""
    return text

# Function to split text into chunks
def split_text(text, chunk_size= 500, overlap=50): # This function splits the text into smaller chunks
    words = text.split() # Split the text into words
    chunks = [] # Initialize an empty list to store the chunks
    for i in range(0, len(words), chunk_size - overlap): # Loop through the words with a step size of chunk_size - overlap
        chunk = ' '.join(words[i:i + chunk_size]) # Create a chunk of text
        if chunk: # If the chunk is not empty, add it to the list
            chunks.append(chunk)
    return chunks

# Function to store embeddings in FAISS index
def create_vector_store(chunks):
    embeddings = embedder.encode(chunks) # Generate embeddings for the text chunks
    dimension = embeddings.shape[1]  # Get the dimension of the embeddings
    index = faiss.IndexFlatL2(dimension)  # Create a FAISS index for L2 distance
    index.add(np.array(embeddings).astype('float32')) # Add the embeddings to the index
    return index, chunks

# Function to query the vector store and get relevant chunks
def search_chunks(index, query, chunks, k=3):
    query_embedding = embedder.encode([query]) # Generate embedding for user query
    distances, indices = index.search(np.array(query_embedding).astype('float32'),k)
    return [chunks[i] for i in indices[0]] # Return the top k relevant chunks based on the indices

# Function to generate a response using Google Generative AI
def generate_answer(context, question):
    full_prompt = f"""
Answer the question using only the information provided in the context. Be accurate and detailed.
if the answer is not in the context, say "The answer is not available in the provided context".
Context: {context}
Question: {question}
Answer:
"""
    model = genai.GenerativeModel(model_name="gemini-2.5-flash")
    response = model.generate_content(full_prompt)
    return response.text.strip()


# Streamlit app configuration
def main():
    st.set_page_config(page_title='Chat with PDF - Gemini 2.5', layout='wide')
    st.title('Chat with PDF - Gemini 2.5')

    if "index" not in st.session_state:
        st.session_state.index = None
        st.session_state.chunks = None

    with st.sidebar:
        st.header("Upload PDF Files")
        uploaded_files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)

        if st.button("Process PDFs"):
            with st.spinner("Processing PDFs..."):
                raw_text = get_pdf_text(uploaded_files)
                chunks = split_text(raw_text)
                index, chunk_list = create_vector_store(chunks)
                st.session_state.index = index
                st.session_state.chunks = chunk_list
                st.success("PDFs processed and vector store created! You can now ask questions.")

user_question = st.text_input("Ask a question about the PDF content:")
if user_question and st.session_state.index is not None:
    with st.spinner("Searching for relevant information..."):
        relevant_chunks = search_chunks(st.session_state.index, user_question, st.session_state.chunks)
        context = "\n\n".join(relevant_chunks)
        if context:
            answer = generate_answer(context, user_question)
            st.write("Answer:", answer)
        else:
            st.write("No relevant information found in the PDF content.")  
elif user_question:
    st.warning("Please upload PDF files and process them before asking questions.") 

if __name__ == "__main__":
    main()                              
import ollama
import chromadb
from pypdf import PdfReader

# 1. Read PDF and split into page chunks
reader = PdfReader("sample.pdf")
chunks = [page.extract_text()
          for page in reader.pages if page.extract_text()]

# 2. Create an in-memory vector database and store embeddings
db = chromadb.Client().create_collection("my_docs")
for i, text in enumerate(chunks):
    emb = ollama.embed(
        model="nomic-embed-text",
        input=text)["embeddings"][0]
    db.add(ids=[str(i)], embeddings=[emb], documents=[text])

# 3. Ask a question and retrieve the top 2 most relevant pages
question = "Summarize the main conclusions of this document."
q_emb = ollama.embed(
    model="nomic-embed-text",
    input=question)["embeddings"][0]
context = "\n\n".join(
    db.query(query_embeddings=[q_emb],
             n_results=2)["documents"][0])

# 4. Generate a grounded answer using your local LLM
response = ollama.chat(model="llama3.2", messages=[
    {"role": "user", "content":
     f"Answer using ONLY this context:\n{context}\n\n"
     f"Question: {question}"}
])
print(response["message"]["content"])

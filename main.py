import os
from dotenv import load_dotenv
import PyPDF2
import chromadb
from sentence_transformers import SentenceTransformer
from openai import AzureOpenAI

# Load env
load_dotenv()

# Azure client
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-15-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

# Embedding model (local)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Vector DB
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="rag-data")


# Step 1: Read PDF
def load_pdf():
    docs = []
    with open("sample-data.pdf", "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                docs.append(text)
    return docs


# Step 2: Store data
def store_data():
    if collection.count() > 0:
        return

    documents = load_pdf()

    for i, doc in enumerate(documents):
        emb = model.encode(doc).tolist()
        collection.add(
            ids=[str(i)],
            embeddings=[emb],
            documents=[doc]
        )


# Step 3: Retrieve
def search(query):
    query_emb = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=3
    )

    return " ".join(results["documents"][0])


# Step 4: Ask Azure OpenAI
def ask_ai(question):
    context = search(question)

    response = client.chat.completions.create(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),  # ⚠️ deployment name
        messages=[
            {"role": "system", "content": "Answer only using the given context."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"}
        ],
        max_tokens=200
    )

    return response.choices[0].message.content


# Step 5: Chat
def chat():
    print("Simple Chatbot (type 'exit' to stop)")

    while True:
        user = input("You: ")

        if user.lower() == "exit":
            print("Bot: Goodbye 👋")
            break

        answer = ask_ai(user)
        print("Bot:", answer)


# Run
if __name__ == "__main__":
    store_data()
    chat()
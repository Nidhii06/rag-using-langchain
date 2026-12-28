
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from filereader import read_multiple_pdfs

load_dotenv()

# Initialize local HuggingFace embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Initialize vector store
vector_store = InMemoryVectorStore(embeddings)

DOC_PATHS = [
    "pdfs/AI_Healthcare_Internship_Mock_Interview_Guide.pdf",
    "pdfs/Dhruv_Sharma_Resume.pdf",
]

# Read multiple PDFs
docs = read_multiple_pdfs(DOC_PATHS)

# Split documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

all_splits = text_splitter.split_documents(docs)

print(f"Loaded {len(docs)} pages and split into {len(all_splits)} chunks")

# Generate embeddings and store documents
vector_store.add_documents(documents=all_splits)

print(f"Indexed {len(all_splits)} chunks")

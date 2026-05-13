import os
import hashlib
import redis

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_redis import RedisVectorStore

from app.utils.config import REDIS_URL

PDF_DIR = "./app/rag/pdf"

retriever = None

# Redis client
redis_client = redis.from_url(REDIS_URL)

# embedding 全局单例
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={
        "local_files_only": True
    },
)


def calc_file_md5(file_path):
    md5 = hashlib.md5()

    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            md5.update(chunk)

    return md5.hexdigest()


def is_pdf_indexed(file_hash):
    return redis_client.exists(f"pdf:{file_hash}")


def mark_pdf_indexed(file_hash):
    redis_client.set(f"pdf:{file_hash}", 1)


def build_pdf_index():
    global retriever

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    all_chunks = []

    # 遍历整个文件夹
    for filename in os.listdir(PDF_DIR):

        if not filename.endswith(".pdf"):
            continue

        pdf_path = os.path.join(PDF_DIR, filename)

        # 计算 hash
        file_hash = calc_file_md5(pdf_path)

        # 已存在则跳过
        if is_pdf_indexed(file_hash):
            print(f"跳过已索引文件: {filename}")
            continue

        print(f"开始索引: {filename}")

        loader = PyPDFLoader(pdf_path)

        docs = loader.load()

        # metadata 很重要
        for doc in docs:
            doc.metadata["source"] = filename

        chunks = splitter.split_documents(docs)

        all_chunks.extend(chunks)

        # 标记已索引
        mark_pdf_indexed(file_hash)

    # 没有新文件
    if not all_chunks:
        print("没有新的 PDF 需要索引")

    else:
        RedisVectorStore.from_documents(
            documents=all_chunks,
            embedding=embeddings,
            redis_url=REDIS_URL,
            index_name="pdf_index"
        )

        print(f"新增 {len(all_chunks)} 个 chunks")

    # 无论如何都初始化 retriever
    vector_store = RedisVectorStore(
        redis_url=REDIS_URL,
        index_name="pdf_index",
        embeddings=embeddings,
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )


def search_pdf(query: str):
    return retriever.invoke(query)

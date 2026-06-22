# from langchain_openai import ChatOpenAI

# llm = ChatOpenAI(
#     api_key=os.getenv("OPENAI_API_KEY"),
#     base_url="https://api.goainexus.xyz/v1",
#     model="gpt-5.4-mini",
#     temperature=0,
#     default_headers={
#         "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"
#     },
# )

# resp = llm.invoke("你好")
# print(resp.content)

"""只有用户想要摇卦占卜抽签时才会使用这个工具"""
import os
import requests, json

os.environ.setdefault(
    "EMBEDDING_MODEL",
    r"E:\Models\BAAI-bge-m3",
)
os.environ.setdefault("EMBEDDING_LOCAL_FILES_ONLY", "true")
os.environ["EMBEDDING_DEVICE"] = "cpu"

KEY = os.getenv("YUANFENJU_API_KEY")
if not KEY:
    raise ValueError("YUANFENJU_API_KEY is not set in .env")

def main():
    api_key = KEY
    url = "https://api.yuanfenju.com/index.php/v1/Zhanbu/meiri"
    result = requests.post(url, data={"api_key": api_key})
    if result.status_code == 200:
        print("======返回数据======")
        # print(result.json())
        string = json.loads(result.text)
        guaming = string["data"]["guaming"]
        detail = string["data"]["description"]
        # image = string["data"]["image"]
        print("卦名：", guaming)
        print("描述：", detail)
        return string["data"]
    else:
        return "技术错误，请稍后再试！"
    

def QQ_fortune():
    """只用用户想要测试QQ号码凶吉时才会使用此工具"""
    url = "https://api.yuanfenju.com/index.php/v1/Jixiong/qq"
    result = requests.post(url, data={"api_key": KEY, "qq": "66792103"})
    if result.status_code == 200:
        print("======返回数据======")
        print(result.json())
        string = json.loads(result.text)

        return string["data"]
    else:
        return "技术错误，请稍后再试！"
    


from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()

def dream_interpretation(topic: str):
    """只有用户想要解梦时才会使用这个工具,需要输入梦境内容,缺少梦境内容则不可用"""
    url = "https://api.yuanfenju.com/index.php/v1/Gongju/zhougong"

    llm = ChatOpenAI(model="deepseek-v4-pro", temperature=0, extra_body={"thinking": {"type": "disabled"}})
    prompt = PromptTemplate.from_template("根据内容提取1个关键词，只返回关键词，内容为：{topic}")
    prompt_value = prompt.invoke({"topic": topic})
    prompt_text = prompt_value.to_string()
    print(prompt_text)
    keyword = llm.invoke(prompt_text).content.strip()
    print("当前提取的关键词为：", keyword)

    result = requests.post(url, data={"api_key": KEY, "title_zhougong": keyword})
    if result.status_code == 200:
        print("======返回数据======")
        # print(result.json())
        string = json.loads(result.text)
        print("解梦：", string["data"])
        return string["data"]
    else:
        return "技术错误，请稍后再试！" 


# dream_interpretation("请帮我解梦，我梦到自己掉牙齿")
from mytools import get_embeddings
from langchain_community.vectorstores import Qdrant
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def test_embedding():
    text = "这句话是词向量测试，它的功能是测试分割以及词向量功能是否正常，因为我要完成模块测试，测试非官方的词嵌入器"
    docs = [Document(page_content=text)]
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=20,
        chunk_overlap=4
    )
    splits = text_splitter.split_documents(docs)
    print(splits)
    qdrant = Qdrant.from_documents(
            splits,
            get_embeddings(),
            path="./local_qdrant",
            collection_name="yunshi",
        )
    
def test_embedding():
    embedding = get_embeddings()
    sample_vector = embedding.embed_query("测试 BGE-M3 向量模型是否可以正常生成向量。")
    print("embedding dimension:", len(sample_vector))
    print("embedding preview:", sample_vector[:5])

    texts = [
        "八字测算需要姓名、性别、出生年月日和出生时辰。",
        "周公解梦可以根据梦境关键词查询相关解释。",
        "向量数据库可以保存网页知识，并支持相似度检索。",
    ]
    docs = [
        Document(page_content=text, metadata={"source": f"embedding_test_{index}"})
        for index, text in enumerate(texts, start=1)
    ]
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=80,
        chunk_overlap=10,
    )
    splits = text_splitter.split_documents(docs)
    print("split count:", len(splits))
    collection_name = "embedding_test"
    qdrant = Qdrant.from_documents(
        splits,
        embedding,
        location=":memory:",
        collection_name=collection_name,
    )
    results = qdrant.similarity_search("怎么用梦境关键词做解梦？", k=2)
    print("search results:")
    for doc in results:
        print("-", doc.page_content)


from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


def test_embedding():
    embedding = get_embeddings()
    sample_vector = embedding.embed_query("测试 BGE-M3 向量模型是否可以正常生成向量。")
    print("embedding dimension:", len(sample_vector))
    print("embedding preview:", sample_vector[:5])

    texts = [
        "八字测算需要姓名、性别、出生年月日和出生时辰。",
        "周公解梦可以根据梦境关键词查询相关解释。",
        "向量数据库可以保存网页知识，并支持相似度检索。",
    ]
    docs = [Document(page_content=text) for text in texts]
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=80,
        chunk_overlap=10,
    )
    splits = text_splitter.split_documents(docs)
    print("split count:", len(splits))

    collection_name = "embedding_test"
    vectors = embedding.embed_documents([doc.page_content for doc in splits])
    client = QdrantClient(location=":memory:")
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=len(sample_vector), distance=Distance.COSINE),
    )
    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=index,
                vector=vector,
                payload={"text": doc.page_content},
            )
            for index, (doc, vector) in enumerate(zip(splits, vectors), start=1)
        ],
    )
    query_vector = embedding.embed_query("怎么用梦境关键词做解梦？")
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=2,
        with_payload=True,
    ).points
    print("search results:")
    for point in results:
        print("-", point.payload["text"], "score:", point.score)


test_embedding()

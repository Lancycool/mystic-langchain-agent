from langchain_community.utilities import SerpAPIWrapper
from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain.agents import tool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import requests, json
from dotenv import load_dotenv

load_dotenv()

QDRANT_PATH = os.getenv("QDRANT_PATH", "./local_qdrant")
RAG_COLLECTION_NAME = os.getenv("RAG_COLLECTION_NAME", "yunshi")
RAG_SEMANTIC_WEIGHT = float(os.getenv("RAG_SEMANTIC_WEIGHT", "0.65"))
RAG_LEXICAL_WEIGHT = 1 - RAG_SEMANTIC_WEIGHT


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is not set in .env")
    return value.strip().strip('"').strip("'")


def get_yuanfenju_api_key() -> str:
    return require_env("YUANFENJU_API_KEY")

def get_token():
    key = os.getenv("TTS_API_KEY")
    region = os.getenv("TTS_REGION", "japanwest")
    fetch_token_url = f"https://{region}.api.cognitive.microsoft.com/sts/v1.0/issueToken"
    if not key:
        raise ValueError("TTS_API_KEY is not set in .env")
    headers = {
        "Ocp-Apim-Subscription-Key": key
    }
    response = requests.post(fetch_token_url, headers=headers, timeout=10)
    if response.status_code != 200:
        print("token endpoint:", fetch_token_url)
        print("status code:", response.status_code)
        print("response:", response.text)
        response.raise_for_status()
    access_token = response.text
    print(access_token)
    return access_token

def get_embeddings():
    model_name = os.getenv("EMBEDDING_MODEL", r"E:\Models\BAAI-bge-m3")
    device = os.getenv("EMBEDDING_DEVICE", "cpu")
    local_files_only = os.getenv("EMBEDDING_LOCAL_FILES_ONLY", "true").lower() in {
        "1",
        "true",
        "yes",
    }
    return HuggingFaceBgeEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device, "local_files_only": local_files_only},
        encode_kwargs={"normalize_embeddings": True},
        query_instruction="为这个句子生成表示以用于检索相关文章：",
    )

@tool
def test():
    """Test tool"""
    return "test"

@tool
def search(query: str):
    """只有需要了解实时信息或不知道的事情的时候才会使用此工具，请记住当前日期是2026年5月，使用此工具时请务必返回最新的、最相关的搜索结果，不要返回过时的信息。"""
    serp = SerpAPIWrapper()
    result = serp.run(query)
    print("实时搜索结果：", result)
    return result

# @tool
# def get_info_from_local_db(query: str):
#     """只有回答关于六合贵人相关问题的时候才会使用这个工具"""
#     client = Qdrant(
#         QdrantClient(path="./local_qdrant"),
#         "yunshi",
#         get_embeddings(),
#     )
#     retriever = client.as_retriever(search_type="mmr")
#     result = retriever.get_relevant_documents(query)
#     return result

@tool
def get_info_from_local_db(query: str):
    """只有需要查询本地知识库资料时才会使用这个工具。工具使用混合检索，同时考虑语义相似度和关键词匹配。"""
    results = hybrid_search_local_db(query=query, limit=4)
    if isinstance(results, str):
        return results

    formatted_results = []
    for index, item in enumerate(results, start=1):
        content = item["content"]
        metadata = item["metadata"]
        source = metadata.get("source", "")
        page = metadata.get("page")
        page_text = f"，页码：{page}" if page is not None else ""
        formatted_results.append(
            f"资料{index}，混合分数{item['score']:.4f}，语义分数{item['semantic_score']:.4f}，关键词分数{item['lexical_score']:.4f}，来源：{source}{page_text}\n{content}"
        )
    return "\n\n".join(formatted_results)


def hybrid_search_local_db(
    query: str,
    limit: int = 4,
    semantic_limit: int = 12,
    lexical_limit: int = 12,
):
    collection_name = RAG_COLLECTION_NAME
    client = QdrantClient(path=QDRANT_PATH)
    try:
        if not client.collection_exists(collection_name=collection_name):
            return "本地知识库还没有可检索的内容，请先调用 /add_urls、/add_pdfs 或 /add_texts 添加资料。"

        embedding = get_embeddings()
        query_vector = embedding.embed_query(query)
        semantic_results = _semantic_search(
            client=client,
            collection_name=collection_name,
            query_vector=query_vector,
            limit=semantic_limit,
        )
        all_records = _load_collection_records(client, collection_name)
        lexical_results = _lexical_search(query=query, records=all_records, limit=lexical_limit)
        merged_results = _merge_hybrid_results(semantic_results, lexical_results)

        if not merged_results:
            return "本地知识库没有检索到相关内容。"
        return merged_results[:limit]
    finally:
        client.close()


def _semantic_search(client: QdrantClient, collection_name: str, query_vector, limit: int):
    points = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=limit,
        with_payload=True,
    ).points

    results = []
    for point in points:
        payload = point.payload or {}
        content = payload.get("page_content") or payload.get("text") or ""
        if not content:
            continue
        results.append(
            {
                "id": str(point.id),
                "content": content,
                "metadata": payload.get("metadata") or {},
                "semantic_raw": float(point.score or 0),
                "lexical_raw": 0.0,
            }
        )
    return results


def _load_collection_records(client: QdrantClient, collection_name: str, batch_size: int = 256):
    records = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            content = payload.get("page_content") or payload.get("text") or ""
            if not content:
                continue
            records.append(
                {
                    "id": str(point.id),
                    "content": content,
                    "metadata": payload.get("metadata") or {},
                    "semantic_raw": 0.0,
                    "lexical_raw": 0.0,
                }
            )
        if offset is None:
            break
    return records


def _lexical_search(query: str, records: list[dict], limit: int):
    if not query.strip() or not records:
        return []

    corpus = [record["content"] for record in records]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform(corpus)
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, matrix).flatten()

    ranked_indexes = scores.argsort()[::-1][:limit]
    results = []
    for index in ranked_indexes:
        score = float(scores[index])
        if score <= 0:
            continue
        record = records[index].copy()
        record["lexical_raw"] = score
        results.append(record)
    return results


def _merge_hybrid_results(semantic_results: list[dict], lexical_results: list[dict]):
    semantic_scores = _normalize_scores({item["id"]: item["semantic_raw"] for item in semantic_results})
    lexical_scores = _normalize_scores({item["id"]: item["lexical_raw"] for item in lexical_results})

    merged = {}
    for item in semantic_results + lexical_results:
        doc_id = item["id"]
        if doc_id not in merged:
            merged[doc_id] = {
                "id": doc_id,
                "content": item["content"],
                "metadata": item["metadata"],
                "semantic_score": 0.0,
                "lexical_score": 0.0,
                "score": 0.0,
            }
        merged[doc_id]["semantic_score"] = max(
            merged[doc_id]["semantic_score"],
            semantic_scores.get(doc_id, 0.0),
        )
        merged[doc_id]["lexical_score"] = max(
            merged[doc_id]["lexical_score"],
            lexical_scores.get(doc_id, 0.0),
        )

    for item in merged.values():
        item["score"] = (
            RAG_SEMANTIC_WEIGHT * item["semantic_score"]
            + RAG_LEXICAL_WEIGHT * item["lexical_score"]
        )

    return sorted(merged.values(), key=lambda item: item["score"], reverse=True)


def _normalize_scores(scores: dict[str, float]):
    if not scores:
        return {}
    min_score = min(scores.values())
    max_score = max(scores.values())
    if max_score == min_score:
        normalized_score = 1.0 if max_score > 0 else 0.0
        return {key: normalized_score for key in scores}
    return {
        key: (value - min_score) / (max_score - min_score)
        for key, value in scores.items()
    }


@tool
def bazi(query : str):
    """只有做八字测算的时候才会使用这个工具，需要用户输入姓名和出生年月日，若缺少则不可用"""
    url = "https://api.yuanfenju.com/index.php/v1/Bazi/cesuan"
    prompt = ChatPromptTemplate.from_template(
        """
你是一个参数查询助手,根据用户输入内容找出相关参数并按json格式返回。
JSON字段如下:"api_key":String(从环境变量 YUANFENJU_API_KEY 读取), "name":String(用户姓名), "sex":Int(性别,0代表男,1代表女),
"type":Int(日历类型,0为农历,1为公历),"year":Int(出生年如:1988), "month":Int(出生月例8), "day":Int(出生日例12),
"hours":Int(出生时 例14), "minute":Int(出生分,不知道或为空默认为0),
若没有找到相关参数，提醒用户告知以上信息，只返回数据结构，不要有其他的评论
用户输入：{query}"""
    )
    parser = JsonOutputParser()
    prompt = prompt.partial(format_insructions=parser.get_format_instructions())
    print("bazi prompt:", prompt)

    chain = prompt | ChatOpenAI(
            model="deepseek-v4-pro",
            temperature=0,
            extra_body={"thinking": {"type": "disabled"}},
        ) | parser
    data = chain.invoke({"query": query})
    data["api_key"] = get_yuanfenju_api_key()
    print("八字查询数据：", data)

    result = requests.post(url=url, data=data)
    if result.status_code == 200:
        print("======返回数据======")
        print(result.json())
        try:
            json = result.json()
            string = "八字为："+json["data"]["bazi_info"]["bazi"]
            return string
        except Exception as e:
            print(e)
            return "八字查询失败，可能是你忘记询问有用户姓名或出生年月日时了。"
        
    else:
        return "技术错误，请稍后再试！"
    

@tool
def divination():
    """只有用户想要占卜抽签时才会使用这个工具"""
    api_key = get_yuanfenju_api_key()
    url = "https://api.yuanfenju.com/index.php/v1/Zhanbu/meiri"
    result = requests.post(url, data={"api_key": api_key})
    if result.status_code == 200:
        print("======返回数据======")
        # print(result.json())
        string = json.loads(result.text)
        print("卦名：", string["data"]["guaming"])
        print("描述：", string["data"]["description"])

        return string["data"]
    else:
        return "技术错误，请稍后再试！" 
        

@tool
def dream_interpretation(topic: str):
    """当用户说出梦见什么时，使用此工具进行解梦,需要输入梦境内容,缺少梦境内容则不可用"""
    api_key = get_yuanfenju_api_key()
    url = "https://api.yuanfenju.com/index.php/v1/Gongju/zhougong"

    llm = ChatOpenAI(model="deepseek-v4-pro", temperature=0)
    prompt = PromptTemplate.from_template("根据内容提取1个关键词，只返回关键词，内容为：{topic}")
    prompt_value = prompt.invoke({"topic": topic})
    keyword = llm.invoke(prompt_value.to_string()).content.strip()
    print("当前提取的关键词为：", keyword)

    result = requests.post(url, data={"api_key": api_key, "title_zhougong": keyword})
    if result.status_code == 200:
        print("======返回数据======")
        # print(result.json())
        string = json.loads(result.text)
        # print("解梦：", string["data"])
        return string["data"]
    else:
        return "技术错误，请稍后再试！" 

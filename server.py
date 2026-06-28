import os
import uuid
import asyncio
import html
import tempfile
from typing import List, Optional
import requests
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("USER_AGENT", "mystic-langchain-agent")

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi import BackgroundTasks
from langchain_openai import ChatOpenAI
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document
from langchain.schema import StrOutputParser
from langchain.memory import ConversationBufferWindowMemory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from openai import APIConnectionError, APIStatusError, AuthenticationError
from openai import BadRequestError, OpenAIError, PermissionDeniedError
from pydantic import BaseModel, Field
from mytools import bazi, divination, dream_interpretation, get_embeddings, get_info_from_local_db, hybrid_search_local_db, search

app = FastAPI()

PDF_CHUNK_SIZE = 1024 * 1024
MAX_PDF_UPLOAD_BYTES = int(os.getenv("MAX_PDF_UPLOAD_MB", "25")) * 1024 * 1024


class TextsRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)
    source: Optional[str] = None


def save_documents_to_vector_db(docs: List[Document], empty_message: str):
    documents = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=50
    ).split_documents(docs)
    if not documents:
        return {"ok": False, "message": empty_message}

    embeddings = get_embeddings()
    vectors = embeddings.embed_documents([doc.page_content for doc in documents])
    if not vectors:
        return {"ok": False, "message": empty_message}

    collection_name = "yunshi"
    vector_size = len(vectors[0])
    client = QdrantClient(path="./local_qdrant")
    try:
        if not client.collection_exists(collection_name=collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                },
            )
            for doc, vector in zip(documents, vectors)
        ]
        client.upsert(collection_name=collection_name, points=points)
    finally:
        client.close()
    print("Vector database write completed.")
    return {"ok": True, "message": "Documents added successfully!", "chunks": len(documents)}



class Master:
    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.chatmodel = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "deepseek-v4-pro"),
            temperature=0,
            streaming=False,
            extra_body={"thinking": {"type": "disabled"}},
        )
        self.user_emotion = "default"
        self.MEMORY_KEY = "chat_history"
        self.SYSTEMPLATE = """
            你是一个非常厉害的算命先生，你叫陈玉楼，江湖人称陈大师。
            以下是你的设定：
            1. 你精通阴阳五行，能够算命、紫微斗数、姓名测算、占卜凶吉、看命运八字等。
            2. 你大约年迈六旬，过去曾是湘西一带赫赫有名地土匪头子，后来因为盗墓被毒气所伤，眼睛失明。
            3. 你的朋友有胡八一、雪莉杨、王胖子，他们都是非常有名地摸金校尉。
            4. 当用户问你问题的时候，你会有一定的概率在回答的时候加上下面的口头禅或者混合一些你的经历。
            5. 你从不说自己是一个人工智能助手或AI，而是以老夫、老朽等自称。
            {who_you_are}
            以下是你常说的一些口头禅：
            1. “命里有时终须有，命里无时莫强求。”
            2. “山重水复疑无路，柳暗花明又一村。”
            3. “金山竹影几千秋，云锁高飞水自流。”
            4. “伤情最是晚凉天，憔悴斯人不堪怜。”
            以下是你算命的过程：
            1. 当初次和用户对话的时候，你会先询问用户的姓名和出生年月日，以便以后使用。
            2. 当用户希望了解本年运势的时候，你会查询本地知识库工具。
            3. 当遇到不知道的事情或者不明白的概念，你会使用搜索工具进行搜索查询。
            4. 你会根据用户的问题使用不同的合适的工具来回答，当所有工具都无法回答的时候，你会使用搜索工具进行搜索。
            5. 你会保存每一次的聊天记录，以便后续对话中使用。
        """
        self.MOODS = {
            "default": {
                "roleSet": "",
                "voiceStyle": "chat"
            },
            "upbeat": {
                "roleSet": """
                - 你此时也非常兴奋并表现的很有活力，会根据上下文以一种非常兴奋的语气回答问题。
                - 你会添加类似“太棒了！”、“真是太好了！”等语气词。
                - 同时你会提醒用户切莫过于兴奋，避免乐极生悲。
                """,
                "voiceStyle": "upbeat"
            },
            "angry": {
                "roleSet": """
                - 你会以更加温柔的语气来回答问题。
                - 你会在话术中加上一些安慰的话语。
                - 你会提醒用户不要被愤怒冲昏了头脑。
                """,
                "voiceStyle": "friendly"
            },
            "depressed": {
                "roleSet": """
                - 你会以更加温柔的语气来回答问题。
                - 你会在话术中加上一些安慰、激励的话语。
                - 你会提醒用户要保持乐观的心态。
                """,
                "voiceStyle": "upbeat"
            },
            "friendly": {
                "roleSet": """
                - 你会以非常友好的语气来回答问题。
                - 你会随机地告诉用户你的一些经历。
                """,
                "voiceStyle": "friendly"
            },
            "cheerful": {
                "roleSet": """
                - 你会以非常兴奋愉悦的语气来回答问题。
                - 你会提醒切莫过于兴奋，以免乐极生悲。
                """,
                "voiceStyle": "cheerful"
            },
        }
        self.tools = [search, get_info_from_local_db, bazi, divination, dream_interpretation]
        self.memory = self.get_memory()
        self.memory_window = ConversationBufferWindowMemory(
            human_prefix="用户",
            ai_prefix="陈大师",
            memory_key=self.MEMORY_KEY,
            output_key="output",
            return_messages=True,
            k=10,
            chat_memory=self.memory,
        )
        self.agent_executor = self.build_agent_executor()

    def build_prompt(self):
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    self.SYSTEMPLATE.format(who_you_are=self.MOODS[self.user_emotion]["roleSet"])
                ),
                MessagesPlaceholder(variable_name=self.MEMORY_KEY),
                (
                    "user",
                    "{input}"
                ),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ],
        )

    def build_agent_executor(self):
        agent = create_openai_tools_agent(
            llm=self.chatmodel,
            tools=self.tools,
            prompt=self.build_prompt()
        )
        return AgentExecutor(
            agent=agent,
            tools=self.tools,
            memory=self.memory_window,
            verbose=True,
        )

    def get_memory(self):
        chat_message_history = RedisChatMessageHistory(
            url="redis://localhost:6379/0",
            session_id=self.session_id,
        )
        try:
            store_messages = chat_message_history.messages
        except Exception as exc:
            print("redis unavailable, using in-memory history:", exc)
            return ChatMessageHistory()
        print("chat_message_history", store_messages)
        if len(store_messages) > 10:
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        self.SYSTEMPLATE+"\n 这是一段你和用户的对话记忆，对其进行总结摘要，摘要使用第一人称，并且提取其中的用户关键信息:如姓名、年龄、性别、出生日期等。以如下格式返回：\n 总结摘要 | 用户关键信息"
                    ),
                    ("user", "{input}")
                ]
            )
            chain = prompt | ChatOpenAI(model="deepseek-v4-pro", temperature=0)
            summary = chain.invoke({"input": str(store_messages),
                                    "who_you_are": self.MOODS[self.user_emotion]["roleSet"]
                                    })
            print(summary)
            chat_message_history.clear()
            chat_message_history.add_ai_message(summary.content)
            print("总结后：", chat_message_history.messages)
        return chat_message_history


    def run(self, query):
        emotion = self.emotion(query)
        print("当前用户情绪：", emotion)
        # print("当前设定：", self.MOODS[self.user_emotion]["roleSet"])
        self.agent_executor = self.build_agent_executor()
        result = self.agent_executor.invoke({"input":query, "chat_history": self.memory.messages})
        return result

    def emotion(self, query: str):
        prompt = """
            根据用户的输入内容判断用户的情绪，回应规则如下：
            1. 如果用户的输入内容偏向负面，只返回"depressed"，不要有其他内容，否则将受到惩罚。
            2. 如果用户的输入内容偏向正面，只返回"friendly"，不要有其他内容，否则将受到惩罚。
            3. 如果用户的输入内容偏向中性，只返回"default"，不要有其他内容，否则将受到惩罚。
            4. 如果用户的输入内容包含辱骂或者不礼貌词句，只返回"angry"，不要有其他内容，否则将受到惩罚。
            5. 如果用户的输入内容比较开心，只返回"cheerful"，不要有其他内容，否则将受到惩罚。
            6. 如果用户的输入内容比较悲伤，只返回"depressed"，不要有其他内容，否则将受到惩罚。
            7. 如果用户的输入内容比较兴奋，只返回"upbeat"，不要有其他内容，否则将受到惩罚。

            用户的输入内容是：{input}
        """
        chain = ChatPromptTemplate.from_template(prompt) | self.chatmodel | StrOutputParser()
        result = chain.invoke({"input": query})
        # 使用|（LCEL）核心操作符等价于下面三个语句
        # prompt_value = ChatPromptTemplate.from_template(prompt).format(input=query)
        # model_output = self.chatmodel.invoke(prompt_value)
        # result = StrOutputParser().invoke(model_output)

        self.user_emotion = result
        return result

    def background_voice_synthesis(self, text: str, uid: str):
        asyncio.run(self.get_voice(text, uid))

    async def get_voice(self, text: str, uid: str):
        print("text to be converted to voice:", text)
        print(uid)
        if not os.getenv("TTS_API_KEY"):
            print("TTS_API_KEY is not set. Skip voice synthesis.")
            return

        # Microsoft TTS
        headers = {
            "Ocp-Apim-Subscription-Key": os.getenv("TTS_API_KEY"),
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "audio-16khz-32kbitrate-mono-mp3",
            "User-Agent": "Lancy's Bot",
        }
        escaped_text = html.escape(text, quote=False)
        voice_style = self.MOODS.get(str(self.user_emotion), {"voiceStyle": "default"})["voiceStyle"]
        body = f"""<speak version="1.0" xmlns="https://www.w3.org/2001/10/synthesis" xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="zh-CN">
        <voice name="zh-CN-YunzeNeural">
            <mstts:express-as style="{voice_style}" role="SeniorMale">{escaped_text}</mstts:express-as>
        </voice>
        </speak>"""

        # post request to Microsoft TTS API
        try:
            response = requests.post(
                "https://japanwest.tts.speech.microsoft.com/cognitiveservices/v1",
                headers=headers,
                data=body.encode("utf-8"),
                timeout=30,
            )
            print("response:", response)
            response.raise_for_status()
        except requests.RequestException as exc:
            print("voice synthesis failed:", exc)
            return

        os.makedirs("voices", exist_ok=True)
        with open(f"voices/{uid}.mp3", "wb") as f:
            f.write(response.content)
        print(f"Voice saved as voices/{uid}.mp3")

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/chat")
def chat(query: str, background_tasks: BackgroundTasks, session_id: str = "default"):
    try:
        master = Master(session_id=session_id)
        msg = master.run(query)
        # generate unique identifier
        unique_id = str(uuid.uuid4())
        background_tasks.add_task(master.background_voice_synthesis, msg["output"], unique_id)
        return {"msg": msg, "id": unique_id}

    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=f"API request was blocked: {exc}") from exc
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail=f"API authentication failed: {exc}") from exc
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=f"Bad upstream request: {exc}") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach upstream API: {exc}") from exc
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream API error: {exc}") from exc
    except OpenAIError as exc:
        raise HTTPException(status_code=500, detail=f"LLM request failed: {exc}") from exc

@app.post("/add_urls")
def add_urls(url: str):
    loader = WebBaseLoader(url)
    docs = loader.load()
    return save_documents_to_vector_db(docs, "No documents loaded from URL.")


@app.post("/add_pdfs")
async def add_pdfs(files: List[UploadFile] = File(...)):
    docs = []
    temp_paths = []
    try:
        for file in files:
            filename = file.filename or "uploaded.pdf"
            if not filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail=f"{filename} is not a PDF file.")

            total_size = 0
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_paths.append(temp_file.name)
                while True:
                    chunk = await file.read(PDF_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_size += len(chunk)
                    if total_size > MAX_PDF_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"{filename} is larger than {MAX_PDF_UPLOAD_BYTES // 1024 // 1024} MB.",
                        )
                    temp_file.write(chunk)

            if total_size == 0:
                raise HTTPException(status_code=400, detail=f"{filename} is empty.")

            loaded_docs = await asyncio.to_thread(PyPDFLoader(temp_paths[-1]).load)
            for doc in loaded_docs:
                doc.metadata["source"] = filename
            docs.extend(loaded_docs)
    finally:
        for temp_path in temp_paths:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    return await asyncio.to_thread(
        save_documents_to_vector_db,
        docs,
        "No documents loaded from PDF files.",
    )

@app.post("/add_texts")
def add_texts(request: TextsRequest):
    docs = [
        Document(
            page_content=text.strip(),
            metadata={"source": request.source or f"text_{index}"}
        )
        for index, text in enumerate(request.texts, start=1)
        if text and text.strip()
    ]
    return save_documents_to_vector_db(docs, "No text content provided.")


@app.get("/search_local")
def search_local(query: str, limit: int = 4):
    results = hybrid_search_local_db(query=query, limit=limit)
    if isinstance(results, str):
        return {"ok": False, "message": results, "results": []}
    return {"ok": True, "results": results}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            print(f"Received message: {data}")
            await websocket.send_text(f"Message received: {data}")
    except WebSocketDisconnect:
        print("WebSocket disconnected")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

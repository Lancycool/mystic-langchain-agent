# LangChain Agent 服务

这是一个基于 FastAPI、LangChain、Qdrant、Redis、Microsoft TTS 和 Telegram Bot 的智能问答服务。项目提供 HTTP 接口和 WebSocket 接口。项目也支持本地知识库检索、工具调用、聊天记忆和语音合成。

## 功能

- FastAPI 提供后端接口。
- LangChain Agent 调用大模型和工具。
- Qdrant 保存本地向量知识库。
- Redis 保存会话历史记录。
- SerpAPI 提供实时搜索能力。
- Microsoft Azure Speech 生成语音文件。
- Telegram Bot 提供聊天入口。

## 项目结构

```text
.
├── server.py           # FastAPI 服务入口
├── mytools.py          # Agent 工具函数
├── tele.py             # Telegram Bot 客户端
├── download_bgem3.py   # 下载 BGE-M3 嵌入模型
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量示例
└── readme.md           # 项目说明
```

本地运行时会生成以下目录。这些目录已经写入 `.gitignore`，不建议上传到 GitHub。

- `local_qdrant/`
- `test_qdrant/`
- `voices/`
- `__pycache__/`

## 环境要求

- Python 3.9 或更高版本
- Redis
- 可用的大模型 API
- 可选：Microsoft Azure Speech
- 可选：Telegram Bot Token

## 安装

```bash
pip install -r requirements.txt
```

## 配置

复制 `.env.example` 为 `.env`，然后填写自己的 key。

```bash
cp .env.example .env
```

主要环境变量如下。

```env
OPENAI_API_KEY=your_openai_or_compatible_api_key
OPENAI_BASE_URL=https://api.example.com/v1
OPENAI_MODEL=deepseek-v4-pro
SERPAPI_API_KEY=your_serpapi_key
TTS_API_KEY=your_azure_speech_key
TTS_REGION=japanwest
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
YUANFENJU_API_KEY=your_yuanfenju_api_key
EMBEDDING_MODEL=E:\Models\BAAI-bge-m3
EMBEDDING_DEVICE=cpu
EMBEDDING_LOCAL_FILES_ONLY=true
```

不要把 `.env` 上传到 GitHub。这个文件通常包含真实 key。

## 启动服务

先启动 Redis。然后运行后端服务。

```bash
python server.py
```

服务默认监听 `http://localhost:8000`。

也可以使用 uvicorn 启动。

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

## 接口

### 健康检查

```http
GET /
```

### 聊天

```http
POST /chat?query=你好&session_id=default
```

接口会返回 Agent 的文本结果。服务会在后台调用 TTS，并把语音文件保存到 `voices/`。

### 添加网页知识

```http
POST /add_urls?url=https://example.com
```

接口会读取网页内容，切分文本，生成向量，并保存到本地 Qdrant。

### WebSocket

```text
ws://localhost:8000/ws
```

## Telegram Bot

后端服务启动后，可以运行 Telegram 客户端。

```bash
python tele.py
```

`tele.py` 会读取 `TELEGRAM_BOT_TOKEN`。如果需要代理，可以设置 `TELEGRAM_PROXY_URL`。

## 嵌入模型

项目默认使用本地 BGE-M3 模型。可以运行下面的脚本下载模型。

```bash
python download_bgem3.py
```

如果模型路径不同，请修改 `.env` 中的 `EMBEDDING_MODEL`。

## 上传 GitHub 前检查

上传前请确认以下内容。

- `.env` 没有被提交。
- `local_qdrant/` 和 `test_qdrant/` 没有被提交。
- `voices/` 没有被提交。
- 代码中没有真实 API key。
- 依赖文件 `requirements.txt` 已经提交。

可以用下面的命令做一次本地检查。

```bash
rg -n "api[_-]?key|token|secret|password|Authorization|Bearer|sk-" .
```

如果命令输出真实 key，请先删除或改成环境变量。

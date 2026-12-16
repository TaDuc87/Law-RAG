# Vietnamese RAG Legal QA System - Hệ thống Hỏi đáp Pháp luật Việt Nam

Hệ thống RAG (Retrieval-Augmented Generation) chuyên dụng cho câu hỏi pháp luật Việt Nam, sử dụng FastAPI + LangGraph + Next.js, với PostgreSQL làm nguồn dữ liệu, Chroma + BM25 cho hybrid retrieval, và 3 model vLLM trên GPU miễn phí.

---

## Kiến trúc hệ thống

```
PostgreSQL (13,744 records) 
    → Startup Index Builder 
    → Chroma (vector) + BM25 (lexical) 
    → Hybrid RRF Fusion 
    → Qwen3-Reranker-0.6B 
    → LLM Filter (Qwen3-8B-FP8) 
    → Grounded Answer Generation
    → FastAPI / Next.js UI
```

### 3 Model vLLM trên GPU Server (Colab/Kaggle T4 14.56GB)

| Model | HuggingFace ID | Port | GPU Memory | Max Len |
|-------|----------------|------|------------|---------|
| **LLM** | `Qwen/Qwen3-8B-FP8` | 8024 | 0.44 (~6.4GB) | 4096 |
| **Reranker** | `Qwen/Qwen3-Reranker-0.6B` | 8025 | 0.10 (~1.5GB) | 4096 |
| **Embeddings** | `Qwen/Qwen3-Embedding-4B` | 8026 | 0.22 (~3.2GB) | 2048 |

**Tổng VRAM: ~11.1GB / 14.56GB** (buffer ~3.5GB)

⚠️ **3 điều kiện bắt buộc để tránh OOM:**
1. **Khởi động tuần tự** (Embedding → Reranker → LLM) - **KHÔNG chạy song song**
2. `--max-model-len 4096` (giảm từ mặc định 32768)
3. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` - set **TRƯỚC** khi import torch/vllm

---

## Cấu hình

**File duy nhất:** `src/backend/config.yaml` - Không dùng `.env`, không ghi đè bằng biến môi trường.

### Các section chính:

```yaml
app:                    # FastAPI host/port (mặc định 8023)
ui:                     # Next.js host/port (mặc định 5173)
llm:                    # LLM endpoint (vLLM port 8024 qua Cloudflare)
  base_url: "https://xxx.trycloudflare.com/v1"    # CÓ /v1
  default_model: "Qwen/Qwen3-8B-FP8"
embeddings:             # Embedding endpoint (vLLM port 8026 qua Cloudflare)
  base_url: "https://xxx.trycloudflare.com/v1"    # CÓ /v1
  model: "Qwen/Qwen3-Embedding-4B"
  max_input_tokens: 2000
short_memory:
  enabled: false        # LangGraph InMemorySaver (session history in RAM)
legal_assistant:
  chat:                 # Cài đặt chat
    streaming: true
    token_streaming: true
  competition:          # Chạy tập test
    enabled: true
    max_concurrency: 12
  reranker:             # Qwen3-Reranker (vLLM port 8025 qua Cloudflare)
    enabled: true
    base_url: "https://xxx.trycloudflare.com"     # KHÔNG /v1
    model: "Qwen/Qwen3-Reranker-0.6B"
    filter_mode: "largest_gap"
  llm_filter:           # LLM lọc context nhiễu
    enabled: true
    min_keep: 1
  postgres:             # PostgreSQL source
    database_url: "postgresql://postgres:postgres@localhost:23432/legal_assistant"
  vector_store:         # Chroma + BM25 hybrid
    mode: "hybrid"      # bm25 | chroma | hybrid
    top_k: 7
    rrf_k: 60
    dense_weight: 3.0
    bm25_weight: 1.0
    bm25_tokenizer: "underthesea"
```

### Lưu ý quan trọng về URL Cloudflare:

| Service | Format URL | Lý do |
|---------|------------|-------|
| LLM | `https://xxx.trycloudflare.com/v1` | Client tự append `/v1/chat/completions` |
| Embeddings | `https://xxx.trycloudflare.com/v1` | Client tự append `/v1/embeddings` |
| Reranker | `https://xxx.trycloudflare.com` | Client tự append `/v1/rerank` |

---

## Chạy dự án

### 1. GPU Server (Colab/Kaggle) - Chạy 3 model vLLM

Mở `run_kaggle.ipynb` và chạy lần lượt các Cell:

| Cell | Nội dung | Thời gian |
|------|----------|-----------|
| 1 | Kiểm tra môi trường (Python, PyTorch, CUDA, GPU) | ~10s |
| 2 | Cài vLLM nightly + deps (Python 3.13 cần nightly) | ~2-3 phút |
| 3 | Setup ENV (HF_TRANSFER, VLLM_WORKER_MULTIPROC_METHOD, PYTORCH_CUDA_ALLOC_CONF) | ~5s |
| 4 | **Khởi động tuần tự 3 model** (Embedding→Reranker→LLM) | **5-8 phút** ⚠️ |
| 5 | Health check `/v1/models` tất cả 3 port | ~10s |
| 6 | Test requests (chat/embeddings/rerank) | ~30s |
| 7 | Tạo 3 Cloudflare tunnels (lấy 3 URL) | ~30s |
| 8 | Keep-alive loop (giám sát VRAM, ping model) | **Giữ chạy** |

**Sau Cell 7:** Copy 3 URL vào `src/backend/config.yaml` local.

### 2. Local Machine - Chạy Backend + UI + PostgreSQL

```bash
# Từ thư mục gốc dự án
cd src/backend

# 1. PostgreSQL
./scripts/compose.sh up -d postgres

# 2. Nạp dữ liệu (13,744 records)
PYTHONIOENCODING=utf-8 uv run python scripts/load_postgres.py --truncate

# 3. Chạy backend (sẽ build Chroma index lần đầu ~10-15 phút)
PYTHONIOENCODING=utf-8 uv run python scripts/run_backend.py

# 4. Terminal mới - Chạy UI
cd ../ui
npm ci
npm run dev
```

### 3. Truy cập

| Service | URL |
|---------|-----|
| **UI (Next.js)** | http://localhost:5173 |
| **Backend API** | http://localhost:8023 |
| **Health Check** | http://localhost:8023/health |
| **API Docs** | http://localhost:8023/docs |
| **PostgreSQL** | localhost:23432 |

---

## Chạy bằng Docker (Production-like)

```bash
# Từ thư mục gốc
cd src/backend

# Build images
./scripts/compose.sh build backend ui

# Khởi động PostgreSQL
./scripts/compose.sh up -d postgres

# Nạp dữ liệu
./scripts/compose.sh run --rm backend python scripts/load_postgres.py --truncate

# Khởi động backend + UI
./scripts/compose.sh up -d backend ui

# Xem logs
./scripts/compose.sh logs -f backend
```

---

## API Endpoints

| Endpoint | Method | Mô tả |
|----------|--------|-------|
| `/api/v1/legal/config` | GET | Cấu hình runtime cho UI |
| `/api/v1/legal/answer` | POST | Trả lời 1 câu hỏi pháp luật |
| `/api/v1/legal/chat` | POST | Chat có session_id (short_memory) |
| `/api/v1/legal/chat/stream` | POST | SSE stream: stages, tokens, result |
| `/api/v1/legal/competition` | POST | Chạy tập test (trả JSON) |
| `/api/v1/legal/competition/stream` | POST | Chạy tập test với SSE progress |
| `/api/v1/legal/batch` | POST | Batch questions (format competition) |
| `/health` | GET | Health check |

### Ví dụ request:

```bash
curl -X POST http://localhost:8023/api/v1/legal/answer \
  -H "Content-Type: application/json" \
  -d '{"question": "Luật giao thông đường bộ quy định gì về tốc độ?", "competition_mode": true}'
```

### Response format (competition):

```json
{
  "id": 1,
  "question": "...",
  "answer": "Câu trả lời grounded...",
  "relevant_docs": ["80/2021/NĐ-CP|Tên văn bản"],
  "relevant_articles": ["80/2021/NĐ-CP|Tên văn bản|Điều 32"],
  "selected_articles": [...],
  "debug": {}
}
```

---

## Competition Mode (Chạy tập test)

```bash
# Từ src/backend/
uv run python scripts/run_competition.py --file path/to/test.json
```

**Input format (JSON array):**
```json
[
  {"id": 1, "question": "Câu hỏi pháp luật..."},
  {"id": 2, "question": "Câu hỏi khác..."}
]
```

**Output:** Tự lưu vào `backend/outputs/competition_<timestamp>_<status>.json`

---

## Xử lý sự cố GPU Server

| Lỗi | Nguyên nhân | Khắc phục |
|-----|-------------|-----------|
| **CUDA OOM** | VRAM vượt 14.56GB | Giảm `gpu_memory_utilization`: LLM 0.40, Reranker 0.08, Embed 0.18 |
| **Model load timeout** | Tải model chậm | Tăng timeout (300s thay vì 180s) |
| **Connection refused** | Server chưa sẵn sàng | Đợi Cell 4 xong, Cell 5 pass trước khi chạy Cell 7 |
| **vLLM import error** | Python 3.13 + vLLM stable | Dùng nightly: `--pre --extra-index-url https://wheels.vllm.ai/nightly` |
| **Cloudflare 502/1033** | Tunnel die / vLLM crash | Restart Cell 4 → Cell 5 → Cell 6 → Cell 7 |
| **ngrok SSL error** | Certificate verify | `verify=False` trong requests |

### Restart Recovery (Colab/Kaggle disconnect):
1. Chạy lại Cell 1-3 (verify + install + env)
2. Chạy lại Cell 4-7 (startup + health + test + tunnels)
3. **Copy 3 URL MỚI** vào local `config.yaml` (URL thay đổi mỗi session)
4. Restart local backend

---

## Chi tiết kỹ thuật

### Luồng Index Building (Backend startup):
1. `initialize_legal_index()` chạy trong FastAPI lifespan
2. Đọc 13,744 records từ PostgreSQL
3. Kiểm tra manifest (`legal_index_manifest.json`): model, URL, search spaces, record counts
4. Rebuild Chroma chỉ khi manifest hoặc collection count mismatch
5. BM25 cache (`legal_bm25_cache.json`) lưu corpus tokenized để tránh tokenize lại tiếng Việt
6. File lock (`.legal_index.lock`) ngăn rebuild đồng thời

### Retrieval Modes (`vector_store.mode`):
- `bm25`: Chỉ lexical (BM25Okapi via rank-bm25)
- `chroma`: Chỉ vector (ChromaDB persistent)
- `hybrid`: RRF fusion (configurable `dense_weight`, `bm25_weight`, `rrf_k`)

### Agent Nodes (LangGraph):
1. **analyze_intent**: LLM phân loại SKIP (chitchat) vs NEXT (pháp luật) - bỏ qua khi competition
2. **prepare_retrieval_query**: Rewrite (thuật ngữ pháp luật) và/hoặc HyDE (giả thuyết trả lời)
3. **retrieve**: Global top-k qua `search_legal_articles` tool
4. **rerank**: Qwen3 cross-encoder với fixed threshold hoặc largest-gap filtering
5. **llm_filter**: LLM chấm PASS/DROP từng article, tôn trọng `min_keep`
6. **generate_answer**: Trả lời grounded, có token streaming
7. **format_submission**: Format output competition (doc_ref, article_ref)

### Vietnamese Tokenization:
- BM25 dùng `underthesea` tokenizer (config: `auto`/`underthesea`/`regex`)

### Legal Article References (Format bài thi):
- `doc_ref`: `law_id|law_name`
- `article_ref`: `law_id|law_name|Điều X`

---

## Development Commands

### Backend (từ `src/backend/`):
```bash
uv run pytest                    # Chạy tests
uv run ruff check .              # Lint
uv run ruff check . --fix        # Auto-fix lint
```

### UI (từ `src/ui/`):
```bash
npm run lint                     # Next.js lint
```

---

## Cấu trúc thư mục quan trọng

```
src/
├── backend/                    # FastAPI + LangGraph
│   ├── config.yaml            # ⭐ Single source of truth
│   ├── pyproject.toml         # Python deps (uv)
│   ├── scripts/
│   │   ├── compose.py         # Docker compose wrapper
│   │   ├── run_backend.py     # Entry point (đọc config.yaml)
│   │   ├── load_postgres.py   # Import data
│   │   └── run_competition.py # Batch test
│   └── src/
│       ├── config.py          # Pydantic Settings (YAML only)
│       ├── main.py            # FastAPI app + lifespan
│       ├── routers/           # /api/v1/legal endpoints
│       ├── schemas/           # Pydantic models
│       ├── services/
│       │   ├── agents/        # Legal assistant + nodes
│       │   ├── vector_store/  # Chroma, BM25, Hybrid, index_builder
│       │   ├── embeddings/    # EmbeddingsClient
│       │   ├── llm/           # LLM client
│       │   ├── reranker/      # Qwen3 reranker client
│       │   └── competition/   # Output persistence
│       └── dependencies.py    # FastAPI DI
├── ui/                         # Next.js 14 (App Router) + TypeScript
│   └── package.json
├── mcp/                        # Data layer (PostgreSQL/Chroma helpers)
└── docker-compose.yml          # Compose với host network
```

---

## Ghi chú quan trọng

- **Python version**: 3.10 (local), 3.13 (Colab - cần vLLM nightly)
- **Không có `.env` files**: Tất cả config trong `backend/config.yaml`
- **Host network mode**: Docker dùng `network_mode: host` để `localhost` trong config.yaml hoạt động trong container
- **UI proxy**: Next.js đọc `backend/config.yaml` trực tiếp mỗi request cho backend port
- **Embedding consistency**: Cùng `EmbeddingsClient` singleton dùng cho build document và query search. Manifest lưu embedding config để tránh cross-model vector reuse
- **Colab Free Tier**: Max 12h/session, URL không cố định nếu không có ngrok authtoken, chỉ có T4 GPU
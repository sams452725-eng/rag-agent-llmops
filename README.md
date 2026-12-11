# Hybrid RAG + LangGraph Multi-Agent LLMOps Platform

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C?logo=langchain)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-Grafana-E6522C?logo=prometheus&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)

사내 문서(PDF/TXT)를 근거로 답하는 **하이브리드 RAG 챗봇**을 **LangGraph 멀티 에이전트**로 구성하고,
운영에 필요한 **LLMOps 요소(프롬프트 버전 관리, 시맨틱 캐시, 메트릭 수집, 오프라인 평가, CI)** 를 함께 구현한 프로젝트입니다.

LangChain LCEL, Chroma/FAISS, bge-m3 임베딩, BM25 하이브리드 검색, LangGraph(StateGraph·ToolNode·메모리)를 공부하며 작성했던
실습 코드를 **하나의 서비스 구조로 다시 설계**한 결과물입니다.

---

## Architecture

```mermaid
flowchart LR
    U[Client / Gradio] -->|POST /chat SSE| API[FastAPI]
    API --> C{Semantic Cache<br/>bge-m3 cosine}
    C -- hit --> API
    C -- miss --> G

    subgraph G[LangGraph StateGraph]
        R[router] -->|retrieve| RT[retrieve<br/>BM25 + Dense → RRF → Reranker]
        R -->|web| W[web_search<br/>Tavily / DuckDuckGo]
        R -->|both: 병렬 fan-out| RT & W
        R -->|direct| A
        RT --> A[answer<br/>versioned prompt]
        W --> A
        A --> GC[grounding_check<br/>hallucination guard]
        GC -- not grounded & retry left --> A
    end

    G --> M[(InMemorySaver<br/>thread memory)]
    RT --> IDX[(FAISS / Chroma<br/>+ chunks.jsonl)]
    API --> P[/metrics/] --> PR[Prometheus] --> GF[Grafana]
```

## 주요 기능

| 영역 | 구현 내용 |
|---|---|
| **Ingestion** | PyPDFLoader/TextLoader 로딩, 한국어 문장 경계(`다. `)를 고려한 `RecursiveCharacterTextSplitter`, 결정적 `chunk_id`(sha1) 부여, FAISS·Chroma 백엔드 선택, `chunks.jsonl` 영속화 |
| **Hybrid Retrieval** | BM25(한국어 문자 bi-gram 토크나이저) + bge-m3 dense 검색을 **RRF(Reciprocal Rank Fusion)를 직접 구현**해 결합, 검색기별 가중치, 선택적 `bge-reranker-v2-m3` cross-encoder 리랭킹 |
| **Multi-Agent (LangGraph)** | `router` → (`retrieve` ∥ `web_search` 병렬 fan-out) → `answer` → `grounding_check` → 근거 부족 시 피드백을 넣어 **자동 재생성(retry)**. `add_messages` + 고정 message id로 재생성 답변이 메모리에서 교체되도록 설계 |
| **Memory** | `InMemorySaver` 체크포인터로 `thread_id` 별 대화 기록 유지, 최근 N턴만 프롬프트에 주입 |
| **Prompt Registry** | YAML 기반 **버전 관리 프롬프트**(`rag_answer@v1/v2` 등), 요청 단위 버전 선택 → A/B 테스트·롤백 가능, 누락 변수 검증 |
| **Semantic Cache** | 임베딩 코사인 유사도 기반 캐시(임계값·LRU·TTL·namespace=모델+프롬프트 버전), 문서 재인덱싱 시 자동 무효화, 근거 검증 통과 답변만 저장 |
| **Serving** | FastAPI `/ingest`(멀티파일 업로드), `/chat`(JSON / **SSE 토큰 스트리밍**), `/prompts`, `/health`, `/metrics` |
| **Observability** | 요청 ID 전파 + **JSON 구조화 로그**, Prometheus 메트릭(요청 지연, 노드별 지연, 토큰 사용량, 검색 hit 수, 캐시 적중, grounding 결과, 라우팅 분포), LangSmith 트레이싱 토글 |
| **Evaluation** | QA 데이터셋으로 **Hit@k, MRR** 측정 + **LLM-as-a-judge**(Faithfulness, Answer Relevance) → Markdown 리포트 자동 생성 |
| **DevOps** | Dockerfile(CPU torch, non-root, healthcheck), docker-compose(api + ui + Prometheus + Grafana), GitHub Actions(ruff + pytest + docker build), pre-commit |

## Tech Stack

`Python 3.11` `LangChain (LCEL)` `LangGraph` `FAISS` `Chroma` `BM25 (rank_bm25)` `HuggingFace bge-m3` `bge-reranker`
`sentence-transformers` `FastAPI` `SSE` `Pydantic Settings` `Prometheus` `Grafana` `LangSmith` `Gradio` `Docker` `GitHub Actions` `pytest` `ruff`

## 프로젝트 구조

```
src/rag_agent/
├── config.py              # pydantic-settings (환경변수/.env)
├── llm.py                 # OpenAI 호환 ChatModel, bge-m3 임베딩, 웹검색 도구 팩토리
├── ingestion.py           # 로딩 · 청킹 · FAISS/Chroma 인덱싱
├── retrieval/
│   ├── fusion.py          # Reciprocal Rank Fusion (직접 구현)
│   ├── hybrid.py          # BM25 + Dense + (Reranker)
│   ├── reranker.py        # cross-encoder 리랭커
│   └── tokenizer.py       # 한국어 BM25 토크나이저
├── agent/
│   ├── state.py           # TypedDict State (+ add_messages)
│   ├── nodes.py           # router / retrieve / web_search / answer / grounding_check
│   └── graph.py           # StateGraph 조립 + 병렬 fan-out + 재시도 루프
├── prompts/templates/*.yaml  # 버전 관리 프롬프트
├── cache.py               # 시맨틱 캐시
├── observability.py       # JSON 로그 · request id · Prometheus 메트릭 · LangSmith
├── service.py             # 인덱스/그래프/캐시 wiring
├── api/main.py            # FastAPI
└── ui/gradio_app.py       # Gradio 데모 (API 클라이언트)
eval/                      # Hit@k, MRR, LLM-as-a-judge
tests/                     # pytest (네트워크 없이 Fake LLM으로 그래프까지 테스트)
monitoring/                # Prometheus / Grafana 설정
```

## Quickstart

```bash
git clone https://github.com/sams452725-eng/rag-agent-llmops.git
cd rag-agent-llmops
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env        # LLM_BASE_URL / LLM_API_KEY / LLM_MODEL 설정

make ingest                 # data/sample 문서 인덱싱
make serve                  # http://localhost:8000/docs
make ui                     # http://localhost:7860
```

Docker로 전체 스택 실행:

```bash
make up   # api:8000, ui:7860, prometheus:9090, grafana:3000
```

> `LLM_BASE_URL`만 바꾸면 OpenAI, vLLM, Ollama, LiteLLM 등 **OpenAI 호환 서버 어디든** 연결됩니다.

## API 예시

```bash
# 문서 업로드 & 인덱싱
curl -F "files=@manual.pdf" -F "files=@faq.txt" http://localhost:8000/ingest

# 일반 응답
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"question": "RRF 점수는 어떻게 계산해?", "thread_id": "user-1"}'

# SSE 스트리밍 + 프롬프트 버전 지정
curl -N -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"question": "하이브리드 검색 장점은?", "stream": true, "prompt_version": "v1"}'
```

응답 예시 (`stream=false`)

```json
{
  "answer": "각 검색기 순위 r에 대해 1/(k+r)을 합산합니다 [1]",
  "route": "retrieve",
  "grounded": true,
  "sources": [{"type": "doc", "source": "rag_overview.txt", "chunk_id": "3f2a...", "score": 0.0325}],
  "cached": false,
  "latency_ms": 1532.4
}
```

## 평가 방법

```bash
make eval         # 검색 품질: Hit@1/3/5, MRR
make eval-judge   # + LLM-as-a-judge: Faithfulness, Answer Relevance, Grounded rate, Latency
python -m eval.run_eval --judge --prompt-version v1   # 프롬프트 버전 간 비교
```

- **Hit@k**: 상위 k개 청크 중 정답 문서가 하나라도 있으면 1
- **MRR**: 정답 문서가 처음 등장한 순위의 역수 평균
- **Faithfulness / Answer Relevance**: 평가용 프롬프트(`judge_*.yaml`)로 1~5점 채점
- 결과는 `eval/reports/report_YYYYMMDD_HHMMSS.md`로 저장됩니다.

> 수치는 사용하는 문서·모델·하드웨어에 따라 달라지므로 README에 고정 수치를 적지 않았습니다. 위 명령으로 직접 재현할 수 있습니다.

## LLMOps 설계 포인트

1. **프롬프트 = 코드**: YAML로 버전 관리 → PR 리뷰, 요청 단위 버전 선택, 평가 스크립트로 버전 간 회귀 비교
2. **비용/지연 최적화**: 시맨틱 캐시(첫 턴 질문만, 모델+프롬프트 버전별 namespace), SSE 스트리밍으로 체감 지연 감소
3. **환각 대응**: `grounding_check` 노드가 JSON verdict로 근거 여부를 판단하고, 실패 시 피드백을 주입해 재생성
4. **관측성**: 노드 단위 latency·토큰·캐시·라우팅 메트릭 → Grafana 대시보드, request id가 포함된 JSON 로그
5. **품질 게이트**: 네트워크 없이 Fake LLM으로 LangGraph 전체 플로우까지 검증하는 pytest + GitHub Actions CI

## Roadmap

- [ ] `PostgresSaver` 기반 영속 메모리 & 멀티 워커
- [ ] vLLM 서빙 + LoRA 어댑터 핫스왑
- [ ] Redis 기반 분산 시맨틱 캐시
- [ ] RAGAS 연동 및 평가 결과 대시보드화
- [ ] Guardrails(PII 마스킹, 프롬프트 인젝션 탐지)

## References

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020
- Cormack et al., *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009
- Chen et al., *BGE M3-Embedding*, 2024
- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)

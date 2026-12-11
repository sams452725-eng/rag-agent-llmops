"""Gradio demo client talking to the FastAPI server (decoupled UI / serving)."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import gradio as gr
import httpx

API_URL = os.getenv("API_URL", "http://localhost:8000")


def chat_fn(
    message: str, history: list[dict[str, Any]], thread_id: str, prompt_version: str
) -> Iterator[str]:
    payload = {
        "question": message,
        "thread_id": thread_id,
        "prompt_version": prompt_version or None,
        "stream": True,
    }
    partial = ""
    with httpx.stream("POST", f"{API_URL}/chat", json=payload, timeout=120) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[len("data: ") :])
            if event["type"] == "token":
                partial += event["content"]
                yield partial
            elif event["type"] == "retry":
                partial = ""
                yield "(근거 검증 실패 - 답변을 다시 생성 중...)"
            elif event["type"] == "final":
                sources = "\n".join(
                    f"- {s.get('source') or s.get('title')} {s.get('url') or ''}".rstrip()
                    for s in event.get("sources", [])
                )
                badge = "✅ grounded" if event.get("grounded") else "⚠️ not grounded"
                yield f"{event['answer']}\n\n---\n**route**: {event.get('route')} | {badge}\n{sources}"


def upload_fn(files: list[str] | None) -> str:
    if not files:
        return "파일을 선택하세요."
    handles = [("files", (os.path.basename(p), open(p, "rb"))) for p in files]  # noqa: SIM115
    try:
        resp = httpx.post(f"{API_URL}/ingest", files=handles, timeout=600)
        resp.raise_for_status()
        return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    finally:
        for _, (_, fh) in handles:
            fh.close()


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Hybrid RAG Agent") as demo:
        gr.Markdown("# Hybrid RAG + LangGraph Agent\nBM25 + bge-m3 하이브리드 검색 · 웹 검색 · 근거 검증")
        thread = gr.Textbox(value=lambda: uuid.uuid4().hex[:8], label="thread_id (대화 메모리)")
        version = gr.Dropdown(choices=["", "v1", "v2"], value="", label="rag_answer prompt version")
        with gr.Tab("Chat"):
            gr.ChatInterface(chat_fn, type="messages", additional_inputs=[thread, version])
        with gr.Tab("문서 업로드"):
            files = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"], type="filepath")
            out = gr.Code(language="json")
            gr.Button("인덱싱").click(upload_fn, inputs=files, outputs=out)
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="0.0.0.0", server_port=int(os.getenv("GRADIO_PORT", "7860")))

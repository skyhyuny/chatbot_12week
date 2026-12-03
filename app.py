"""
문제 10. Streamlit 날씨 분석 챗봇 (문제 9 MCP 서버 연결)

- LLM: Google Gemini (도구 호출 / function calling 지원)
- MCP 서버 URL과 API 키는 Streamlit Secrets 로만 관리 (코드·커밋에 없음)
    MCP_SERVER_URL = "https://<horizon 배포 주소>/mcp"
    GEMINI_API_KEY = "..."
    GEMINI_MODEL   = "gemini-flash-latest"   # 선택
- 응답마다 어떤 도구가 어떤 인자로 호출됐는지 화면에 표시 (민감 정보는 마스킹)
"""
import asyncio
import json
import re

import streamlit as st
from fastmcp import Client
from google import genai
from google.genai import types

SYSTEM_PROMPT = """당신은 날씨 데이터 분석가입니다. 사용자의 질문을 분석해 필요한 MCP 도구를 스스로 선택하고 조합해 답합니다.

[도구 사용 규칙]
1. 날씨·기온·강수·지역 정보는 반드시 도구를 호출해서 얻은 결과로만 답합니다.
2. 도시 이름만 주어지면 먼저 search_location 으로 위도·경도를 얻고, 그 값을 get_current_weather 또는 get_daily_forecast 에 넘깁니다. 지역 검색은 영문 도시명으로 하는 것이 정확합니다.
3. 도구 결과에 없는 내용(수치, 날짜, 원인, 전망 등)은 절대 임의로 만들어 내지 않습니다. 추측이 필요하면 추측이라고 밝힙니다.
4. 도구가 {"ok": false} 를 반환하면 그 오류 내용을 사용자에게 그대로 알리고 결과를 지어내지 않습니다.
5. 제공된 도구로 답할 수 없는 질문(주가, 뉴스, 환율, 과거 기상 기록, 일반 상식 등)은 "제공된 도구로는 답할 수 없습니다"라고 한계를 분명히 밝히고, 도구로 가능한 범위를 안내합니다.

[답변 형식]
- 한국어로, 핵심 수치를 먼저 제시하고 간단한 분석(비교, 추이, 주의할 점)을 덧붙입니다.
- 마지막 줄에 사용한 데이터 출처를 "출처: Open-Meteo (MCP 도구 결과)" 로 적습니다."""

SENSITIVE = re.compile(r"(key|token|secret|password|auth|credential)", re.I)

st.set_page_config(page_title="날씨 분석 챗봇", page_icon="🌤️")


def get_secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return default


MCP_URL = get_secret("MCP_SERVER_URL")
API_KEY = get_secret("GEMINI_API_KEY")
MODEL = get_secret("GEMINI_MODEL", "gemini-flash-latest")


# Gemini 서버 혼잡(503/429) 시 잠시 기다렸다 재시도하고, 계속 혼잡하면 다른 모델로 대체
RETRY_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded", "high demand")
FALLBACK_MODELS = ["gemini-4-hydrogen", "gemini-flash-latest", "gemini-flash-lite-latest"]


async def generate_with_retry(client, model_state: dict, contents, config):
    """첫 호출에서 응답한 모델을 기억해 같은 질문 안에서는 그 모델만 사용"""
    if model_state.get("model"):
        candidates = [model_state["model"]]
    else:
        candidates = [MODEL] + [m for m in FALLBACK_MODELS if m != MODEL]
    last_err = None
    for m in candidates:
        for attempt in range(3):
            try:
                resp = await client.aio.models.generate_content(model=m, contents=contents, config=config)
                model_state["model"] = m
                return resp
            except Exception as e:
                last_err = e
                if any(k in str(e) for k in RETRY_MARKERS):
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                raise
    raise last_err


def mask_args(args: dict) -> dict:
    """도구 인자 중 민감 정보(키·토큰 등)는 화면에 표시하지 않음"""
    return {k: ("****" if SENSITIVE.search(k) else v) for k, v in (args or {}).items()}


def result_to_data(res):
    data = getattr(res, "structured_content", None)
    if data is None:
        texts = [getattr(c, "text", "") for c in (res.content or [])]
        txt = "\n".join(t for t in texts if t)
        try:
            data = json.loads(txt)
        except Exception:
            data = {"text": txt}
    if getattr(res, "is_error", False) and isinstance(data, dict):
        data.setdefault("ok", False)
    return data


async def run_chat(history: list[dict], question: str):
    """질문 1건 처리: Gemini가 도구를 고르면 MCP로 실행하고 결과를 돌려주는 과정을 반복"""
    client = genai.Client(api_key=API_KEY)
    calls_log = []
    model_state = {}
    async with Client(MCP_URL) as mcp:
        mcp_tools = await mcp.list_tools()
        decls = [types.FunctionDeclaration(name=t.name, description=t.description or "",
                                           parameters_json_schema=t.inputSchema) for t in mcp_tools]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=decls)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        contents = [types.Content(role=m["role"], parts=[types.Part.from_text(text=m["text"])]) for m in history]
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

        for _ in range(6):  # 도구 호출 최대 6단계
            resp = await generate_with_retry(client, model_state, contents, config)
            fcalls = resp.function_calls or []
            if not fcalls:
                st.session_state["last_model"] = model_state.get("model", MODEL)
                return (resp.text or "").strip(), calls_log
            contents.append(resp.candidates[0].content)   # 모델 응답(사고 서명 포함) 보존
            parts = []
            for fc in fcalls:
                args = dict(fc.args or {})
                try:
                    res = await mcp.call_tool(fc.name, args, raise_on_error=False)
                    data = result_to_data(res)
                except Exception as e:   # 도구 하나가 실패해도 대화는 계속
                    data = {"ok": False, "error": f"도구 호출 실패: {e}"}
                calls_log.append({"tool": fc.name, "args": mask_args(args), "result": data})
                parts.append(types.Part.from_function_response(name=fc.name, response={"result": data}))
            contents.append(types.Content(role="user", parts=parts))
        return "도구 호출 단계가 너무 많아 답변을 마치지 못했습니다. 질문을 나눠서 다시 시도해 주세요.", calls_log


def show_calls(calls, model=None):
    if model:
        st.caption(f"🤖 응답 모델: {model}")
    if not calls:
        st.caption("🔧 도구 호출 없음 (도구로 답할 수 없는 질의이거나 도구가 필요 없는 질의)")
        return
    st.caption(f"🔧 도구 호출 {len(calls)}회")
    for i, c in enumerate(calls, 1):
        with st.expander(f"{i}. {c['tool']}({json.dumps(c['args'], ensure_ascii=False)})", expanded=False):
            st.json(c["result"])


# ── 화면 ──────────────────────────────────────────────────────────────
st.title("🌤️ 날씨 분석 챗봇")
st.caption("문제 9의 MCP 서버(Open-Meteo 날씨 도구)를 Gemini가 선택·조합해 답합니다.")

with st.sidebar:
    st.subheader("설정")
    st.write(f"**LLM**: Google Gemini  \n**모델**: `{MODEL}`")
    st.write("**MCP 서버**:", "연결 정보 있음 ✅" if MCP_URL else "Secrets 필요 ❌")
    st.write("**API 키**:", "등록됨 ✅ (값은 표시하지 않음)" if API_KEY else "Secrets 필요 ❌")
    with st.expander("시스템 프롬프트"):
        st.text(SYSTEM_PROMPT)
    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.rerun()

if not (MCP_URL and API_KEY):
    st.error("Streamlit Secrets에 MCP_SERVER_URL 과 GEMINI_API_KEY 를 등록해 주세요.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"] if m["role"] == "user" else "assistant"):
        st.markdown(m["text"])
        if m["role"] == "model":
            show_calls(m.get("calls", []), m.get("model"))

if q := st.chat_input("예: 서울의 앞으로 3일 날씨를 분석해줘"):
    with st.chat_message("user"):
        st.markdown(q)
    history = [{"role": m["role"], "text": m["text"]} for m in st.session_state.messages]
    with st.chat_message("assistant"):
        with st.spinner("도구를 선택하고 데이터를 조회하는 중…"):
            st.session_state["last_model"] = None
            try:
                answer, calls = asyncio.run(run_chat(history, q))
            except Exception as e:
                answer, calls = f"오류가 발생했습니다: {type(e).__name__}: {e}", []
        used_model = st.session_state.get("last_model")
        st.markdown(answer)
        show_calls(calls, used_model)
    st.session_state.messages.append({"role": "user", "text": q})
    st.session_state.messages.append({"role": "model", "text": answer, "calls": calls, "model": used_model})

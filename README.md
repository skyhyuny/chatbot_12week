# 12주차 문제 10 - Streamlit 날씨 분석 챗봇

문제 9의 MCP 서버(Prefect Horizon 배포)를 Gemini(도구 호출 지원 모델)와 연결한 챗봇입니다.

- LLM: Google Gemini (`GEMINI_MODEL`, 기본 `gemini-flash-latest`)
- MCP 서버 URL과 API 키는 **Streamlit Secrets**로만 관리합니다. (`.streamlit/secrets.toml`은 .gitignore 처리)
- 답변마다 호출된 도구 이름과 인자를 화면에 표시하며, 민감 정보는 마스킹합니다.

## Secrets 예시 (Streamlit Cloud → App settings → Secrets)
```toml
MCP_SERVER_URL = "https://<배포 주소>/mcp"
GEMINI_API_KEY = "<발급받은 키>"
GEMINI_MODEL = "gemini-flash-latest"
```

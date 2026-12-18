"""多轮对话指代消解与 Query 改写"""
import logging
from app.config import get_settings
from app.schemas import ChatMessage

logger = logging.getLogger("docmind.rewrite")

_REWRITE_SYSTEM = (
    "你是检索查询改写助手。结合对话历史，将用户的最新追问改写为一句独立、完整、"
    "无指代歧义的中文检索问题。如果原问题已经完整清晰，直接原样返回。"
    "不要回答问题，不要解释，只输出改写后的单句问题。"
)


def rewrite_query(query: str, history: list[ChatMessage], client=None) -> str:
    """多轮指代消解：无历史或未配置 LLM 时直接返回原问题"""
    if not history:
        return query

    s = get_settings()
    if client is None and not s.llm_api_key:
        return query

    recent = history[-4:]
    hist_text = "\n".join(
        f"{'用户' if m.role == 'user' else '助手'}：{m.content[:200]}"
        for m in recent
    )

    try:
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=s.llm_api_key, base_url=s.llm_base_url or None)

        resp = client.chat.completions.create(
            model=s.llm_model,
            messages=[
                {"role": "system", "content": _REWRITE_SYSTEM},
                {
                    "role": "user",
                    "content": f"对话历史：\n{hist_text}\n\n最新问题：{query}",
                },
            ],
            temperature=0.0,
        )
        rewritten = (resp.choices[0].message.content or "").strip()
        return rewritten or query
    except Exception as e:
        logger.warning("Query 改写失败，回退原问题: %s", e)
        return query

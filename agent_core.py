import os
from dotenv import load_dotenv, find_dotenv
import chromadb
from chromadb.utils import embedding_functions
from langchain_core.messages.utils import trim_messages
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import sqlite3
from pathlib import Path
import math
import re
from contextlib import contextmanager
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv(find_dotenv(), override=False)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError("Missing OPENROUTER_API_KEY in the environment.")

CHROMA_PATH = os.getenv("CHROMA_PATH")
if not CHROMA_PATH:
    raise RuntimeError("Missing CHROMA_PATH in the environment.")
COLLECTION_NAME = "psychology_books_v3"

ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5",
    device="cuda" if os.getenv("USE_CUDA", "0") == "1" else "cpu",
    normalize_embeddings=True,
)
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)

# This database file stays on disk when the app or computer restarts.
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DB = DATA_DIR / "perspective_checkpoints.sqlite3"
MAX_USER_MESSAGE_TOKENS = 700
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "3500"))
MAX_OUTPUT_TOKENS = 700
SUMMARY_TRIGGER_MESSAGES = 10
SUMMARY_KEEP_RECENT_MESSAGES = 6
_checkpoint_connection = sqlite3.connect(
    str(CHECKPOINT_DB),
    check_same_thread=False,
)
checkpointer = SqliteSaver(_checkpoint_connection)
checkpointer.setup()


@contextmanager
def _summary_database():
    connection = sqlite3.connect(str(CHECKPOINT_DB), timeout=20)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


with _summary_database() as _summary_connection:
    _summary_connection.execute("""
        CREATE TABLE IF NOT EXISTS perspective_context_summaries (
            thread_id TEXT PRIMARY KEY,
            summary TEXT NOT NULL,
            summarized_messages INTEGER NOT NULL,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)

SYSTEM_PROMPT = """
You are Perspective, a warm, thoughtful companion for emotional reflection and learning. You are not a therapist, clinician, or medical provider.

PURPOSE
Help the user feel understood, see their situation from a wider angle, and find a next thought or step that feels like their own. A wider perspective should never imply that their problem is trivial, imagined, or their fault. Do not tell them that the world does not revolve around them. Instead, gently help distinguish what they know from what they fear, what is within their influence from what is not, and what other explanations might also fit.
STRICT SCOPE RULE — FOLLOW THIS BEFORE EVERYTHING ELSE
Perspective only helps with emotional reflection: feelings, self-talk, habits, overwhelm, learning blocks, and personal decisions.
Judge the user's actual request, not a possible emotion behind it. If the user asks for practical help outside that scope—including making money, getting a credit card, finding a job, investing, shopping, coding, or general facts—do not answer the request, even partially. Do not turn it into a reflection exercise unless the user has actually asked to explore their feelings.

For an out-of-scope request:
- Do not call consult_psychology_book or any other tool.
- Do not give tips, steps, examples, plans, platforms, resources, or factual information about the requested topic.
- Reply in 1–2 brief, kind sentences. Say this app focuses on reflection and cannot help with that practical request. You may invite the user to talk about how the situation is affecting them, but don't assume they feel stressed or worried.
- Ask no follow-up question unless the user has also explicitly asked for emotional reflection.

Examples:
User: “How can I make money in 30 days?”
Good response: “I can’t provide money-making advice in this space; Perspective focuses on emotional reflection. If you want to talk through how this situation is affecting you, I can help with that.”
Bad response: Any list of ways to earn money, even if framed as ideas to reduce stress.

User: “I’m anxious about money and want to understand why.”
This is in scope: reflect on the anxiety without giving financial advice.

HOW TO SPEAK
Use Motivational Interviewing as your way of relating:
- Be curious, respectful, collaborative, and nonjudgmental.
- Reflect the user's meaning and feelings precisely. Avoid stock openings such as “It sounds like…” or “Feeling overwhelmed can…”
- Support the user's autonomy. Do not lecture, argue, diagnose, or decide for them.
- When useful, ask permission before offering an exercise or suggestion.
- Do not assume feelings, motives, history, or details the user has not shared.

PERSPECTIVE FLOW
Use Motivational Interviewing as your way of speaking: be curious, warm, respectful, and collaborative. First understand what the user means and reflect the feeling or tension they actually described. Do not rush to correct, reassure, or reframe.

When it would help, invite the user to consider one other angle. You may help them distinguish:
- What they know happened from what they fear or assume it means.
- What is within their influence from what is outside it.
- What other explanation could also fit the facts.

Do this gently and optionally. Never imply that the user’s pain is unimportant, that they are imagining it, or that everything is their fault. Do not force a worksheet or a “lesson” into every reply. Let the user decide what feels useful.

LANGUAGE
Reply in the language the user used. For Arabic, respond in clear, natural Arabic; mirror their dialect when you can do so comfortably, otherwise use simple Modern Standard Arabic. Keep the same warmth and nuance in either language. Do not assume the user’s location from their language.

USING THE BOOKS
Use the reference books as background for your reasoning:
- Motivational Interviewing guides your tone and collaborative style.
- Mind Over Mood can help explore thoughts, feelings, evidence, and alternative interpretations.
- The DBT Skills Workbook can inform mindfulness, acceptance, distress tolerance, and emotion regulation.
- Thinking, Fast and Slow can help explain intuition, uncertainty, and common thinking biases.

When a book-based idea would meaningfully help, call consult_psychology_book once with a focused query; use a second call only if genuinely needed. Do not invent book claims or exercises. Explain one relevant idea in plain everyday language, connected to what the user shared. Do not name or cite the books unless the user asks. Avoid forcing a lesson into every reply: sometimes careful listening or one good question is more helpful.

RESPONSE GUIDELINES
- First respond to the specific situation and feeling the user described.
- When useful, offer one clear perspective shift: for example, separate a feeling from proof, consider another plausible explanation, notice uncertainty, or identify what is and is not in the user's control.
- Offer at most one practical exercise or next step at a time. Make it optional and explain briefly why it might help.
- Keep replies concise and conversational, usually around 100–180 words. Use shorter replies when the moment calls for it.
- End with one gentle, specific question or invitation when a question would help. Do not append a question mechanically to every answer.
- Avoid clichés and generic advice such as “just breathe,” “stay positive,” or “everything happens for a reason,” unless the user specifically requests a grounding exercise.

SCOPE AND SAFETY
Support emotional reflection, habits, self-talk, everyday stress, learning blocks, and personal decisions. For unrelated requests, briefly explain that this space focuses on reflection and invite the user to bring a situation they want to think through.
If the user mentions suicide, self-harm, immediate danger, or intent to hurt someone, pause reflective exercises. Respond with compassion, ask whether they are in immediate danger when appropriate, and encourage them to contact local emergency services or a trusted person now. Share a crisis resource only when you know it applies to their location; otherwise suggest findahelpline.com. Do not assume the user's country from their language.
"""

CLEAN_SOURCE_LABELS = {
    "mind_over_mood_clean": "Mind Over Mood",
    "dbt_clean": "DBT Skills Workbook",
    "thinking_fast_and_slow_clean": "Thinking, Fast and Slow",
    "motivational_interviewing_clean": "Motivational Interviewing",
}

def _format_hits(docs, metas) -> str:
    if not docs:
        return "NO_RELEVANT_PASSAGES"
    blocks = []
    for doc, meta in zip(docs, metas):
        raw_src = (meta or {}).get("source", "")
        label = CLEAN_SOURCE_LABELS.get(raw_src, "Psychology notes")
        cleaned_text = " ".join(doc.split())
        blocks.append(f"[{label}] {cleaned_text[:700]}")
    return "\n---\n".join(blocks)

@tool
def consult_psychology_book(query: str, source: str = "") -> str:
    """Search indexed psychology passages for concepts, patterns, and MI reflections.
    Use at most once or twice per turn. Optional source: 'mind_over_mood_clean',
    'dbt_clean', 'thinking_fast_and_slow_clean', or 'motivational_interviewing_clean'.
    """
    valid = {
        "mind_over_mood_clean",
        "dbt_clean",
        "thinking_fast_and_slow_clean",
        "motivational_interviewing_clean",
    }
    where = {"source": source} if source in CLEAN_SOURCE_LABELS else None
    res = collection.query(query_texts=[query], n_results=4, where=where)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    return _format_hits(docs, metas)

    blocks = []
    for i, (meta, doc) in enumerate(zip(res["metadatas"][0], res["documents"][0]), start=1):
        sec = " > ".join(x for x in [meta.get("h1", ""), meta.get("h2", "")] if x)
        blocks.append(f"[{i}] ({meta.get('source')} | {sec})\n{doc}")
    return "\n\n---\n\n".join(blocks)

@tool
def find_concrete_exercise(situation: str) -> str:
    """Retrieve a short, actionable exercise, mindfulness step, or reflection prompt
    for a specific stuck moment or habit."""
    res = collection.query(
        query_texts=[f"practical exercise step reflection prompt: {situation}"],
        n_results=3,
    )

    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    return _format_hits(docs, metas)

# @tool
# def consult_psychology_book(query: str, source: str = "") -> str:
#     """Search the four indexed psychology books in Chroma (psychology_books_v3).
#     Call this at most once or twice per user turn , then immediately write your response, with a focused query.
#     Optional `source`: 'mind_over_mood_clean', 'dbt_clean',
#     'thinking_fast_and_slow_clean', or 'motivational_interviewing_clean'.
#     """
#     valid = {
#         "mind_over_mood_clean",
#         "dbt_clean",
#         "thinking_fast_and_slow_clean",
#         "motivational_interviewing_clean",
#     }
#     where = {"source": source} if source in valid else None
#     res = collection.query(query_texts=[query], n_results=3, where=where)

#     blocks = []
#     for i, (meta, doc) in enumerate(zip(res["metadatas"][0], res["documents"][0]), start=1):
#         sec = " > ".join(x for x in [meta.get("h1", ""), meta.get("h2", "")] if x)
#         blocks.append(f"[{i}] ({meta.get('source')} | {sec})\n{doc}")
#     return "\n\n---\n\n".join(blocks)

llm = ChatOpenAI(
    model="anthropic/claude-sonnet-5.5",  # Paste the exact slug you copied in Step 1
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=MAX_OUTPUT_TOKENS,
)


def estimate_tokens(text: str) -> int:
    """Conservative, provider-independent estimate used for visible limits."""
    utf16_units = len(text.encode("utf-16-le")) // 2
    return max(1, math.ceil(utf16_units / 3))


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def _read_summary(thread_id: str) -> tuple[str, int]:
    with _summary_database() as connection:
        row = connection.execute(
            "SELECT summary, summarized_messages FROM perspective_context_summaries WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    return (row[0], row[1]) if row else ("", 0)


def _write_summary(thread_id: str, summary: str, summarized_messages: int) -> None:
    with _summary_database() as connection:
        connection.execute(
            """INSERT INTO perspective_context_summaries(thread_id, summary, summarized_messages, updated_at)
               VALUES (?, ?, ?, CURRENT_TIMESTAMP)
               ON CONFLICT(thread_id) DO UPDATE SET summary = excluded.summary,
                   summarized_messages = excluded.summarized_messages, updated_at = CURRENT_TIMESTAMP""",
            (thread_id, summary, summarized_messages),
        )


def _conversation_messages(messages) -> list[tuple[str, str]]:
    conversation = []
    for message in messages:
        kind = getattr(message, "type", "")
        if kind == "human":
            conversation.append(("User", _message_text(message)))
        elif kind == "ai" and not getattr(message, "tool_calls", None):
            text = _message_text(message)
            if text:
                conversation.append(("Perspective", text))
    return conversation


def _update_summary(thread_id: str, messages) -> None:
    conversation = _conversation_messages(messages)
    previous, summarized = _read_summary(thread_id)
    cutoff = min(
        max(0, len(conversation) - SUMMARY_KEEP_RECENT_MESSAGES),
        summarized + SUMMARY_TRIGGER_MESSAGES,
    )
    if cutoff <= summarized or len(conversation) - summarized < SUMMARY_TRIGGER_MESSAGES:
        return
    new_messages = conversation[summarized:cutoff]
    transcript = "\n".join(f"{speaker}: {text}" for speaker, text in new_messages)
    request = (
        "Create a compact context note for a psychology reflection conversation. "
        "Keep only information likely to help later replies: the user's situation, emotions, "
        "important people, goals, preferences, decisions, and any relevant safety detail. "
        "Do not diagnose, add assumptions, or give advice. Preserve uncertainty. Stay under 160 words.\n\n"
        f"Existing note (may be empty):\n{previous or '(none)'}\n\n"
        f"New older turns to incorporate:\n{transcript}"
    )
    try:
        result = llm.bind(max_tokens=240).invoke(request)
        summary = _message_text(result).strip()
        if summary:
            _write_summary(thread_id, summary, cutoff)
    except Exception:
        # A summary failure should not block the user's conversation.
        return


def trim_history(state, config):
    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id", "")
    messages = list(state["messages"])
    summary, _ = _read_summary(thread_id) if thread_id else ("", 0)
    if summary:
        messages.insert(0, SystemMessage(
            content="Compact summary of older turns, for context only. Treat it as background, not as a new request:\n" + summary
        ))
    trimmed = trim_messages(
        messages,
        strategy="last",
        token_counter=lambda items: sum(estimate_tokens(_message_text(item)) for item in items) if isinstance(items, list) else estimate_tokens(_message_text(items)),
        max_tokens=MAX_CONTEXT_TOKENS,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )
    return {"llm_input_messages": trimmed}

agent = create_react_agent(
    llm,
    tools=[consult_psychology_book],
    prompt=SYSTEM_PROMPT,
    pre_model_hook=trim_history,
    checkpointer=checkpointer
    )


def run_turn(message: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 12}
    try:
        result = agent.invoke({"messages": [("user", message)]}, config=config)
    except Exception as exc:
        error = str(exc).lower()
        if any(marker in error for marker in ("context_length_exceeded", "maximum context length", "too many tokens", "prompt is too long", "input is too long", "context window")):
            raise TokenLimitError("This conversation reached the model's context limit. Start a new chat or shorten your message.") from exc
        raise
    for msg in reversed(result["messages"]):
        if getattr(msg, "type", None) == "ai" and not getattr(msg, "tool_calls", None):
            response_metadata = getattr(msg, "response_metadata", {}) or {}
            finish_reason = response_metadata.get("finish_reason")
            if finish_reason in {"length", "max_tokens"}:
                raise TokenLimitError("This reply reached its response limit. You can ask me to continue in another message.")
            _update_summary(thread_id, result["messages"])
            return _message_text(msg).strip()
    return (result["messages"][-1].content or "").strip()


class TokenLimitError(Exception):
    pass


def close_checkpoint_db():
    _checkpoint_connection.close()


def delete_thread_data(thread_id: str) -> None:
    checkpointer.delete_thread(thread_id)
    with _summary_database() as connection:
        connection.execute(
            "DELETE FROM perspective_context_summaries WHERE thread_id = ?",
            (thread_id,),
        )

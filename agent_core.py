import logging
import math
import threading
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import RemoveMessage, SystemMessage
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent

from db import connect

logger = logging.getLogger("uvicorn.error")

load_dotenv(find_dotenv(), override=False)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError("Missing OPENROUTER_API_KEY in the environment.")

CHROMA_PATH = os.getenv("CHROMA_PATH")
if not CHROMA_PATH:
    raise RuntimeError("Missing CHROMA_PATH in the environment.")
COLLECTION_NAME = "psychology_books_v4"
CHROMA_DB = Path(CHROMA_PATH) / "chroma.sqlite3"
if not CHROMA_DB.is_file():
    raise RuntimeError(f"Chroma database not found: {CHROMA_DB}")

_SEARCH_STOP_WORDS = {
    "about", "after", "again", "also", "and", "are", "because", "been", "before",
    "being", "between", "both", "but", "can", "could", "does", "doing", "down",
    "each", "for", "from", "had", "has", "have", "here", "how", "into", "its",
    "just", "more", "most", "not", "now", "only", "other", "our", "out", "over",
    "same", "should", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "too", "under",
    "very", "was", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your",
}


def _fts_search(query: str, *, source: str = "", category: str = "", limit: int = 4):
    """Search Chroma's existing FTS5 index without loading an embedding model."""
    terms = list(dict.fromkeys(
        term for term in re.findall(r"\w{3,}", query, flags=re.UNICODE)
        if term.casefold() not in _SEARCH_STOP_WORDS
    ))
    if not terms:
        return []
    # Quoting each token prevents user text from becoming FTS query syntax.
    match_query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms[:24])
    filters = ["embedding_fulltext_search MATCH ?"]
    parameters: list[object] = [match_query]
    if source:
        filters.append("rowid IN (SELECT id FROM embedding_metadata WHERE key = 'source' AND string_value = ?)")
        parameters.append(source)
    if category:
        filters.append("rowid IN (SELECT id FROM embedding_metadata WHERE key = 'category' AND string_value = ?)")
        parameters.append(category)
    parameters.append(limit)
    sql = f"""
        WITH ranked AS (
            SELECT rowid, bm25(embedding_fulltext_search) AS score
            FROM embedding_fulltext_search
            WHERE {' AND '.join(filters)}
            ORDER BY score
            LIMIT ?
        )
        SELECT ranked.rowid, f.string_value AS document,
               MAX(CASE WHEN m.key = 'source' THEN m.string_value END) AS source,
               MAX(CASE WHEN m.key = 'category' THEN m.string_value END) AS category,
               MAX(CASE WHEN m.key = 'h1' THEN m.string_value END) AS h1,
               MAX(CASE WHEN m.key = 'h2' THEN m.string_value END) AS h2,
               ranked.score
        FROM ranked
        JOIN embedding_fulltext_search AS f ON f.rowid = ranked.rowid
        LEFT JOIN embedding_metadata AS m ON m.id = f.rowid
        GROUP BY ranked.rowid
        ORDER BY ranked.score
    """
    # The book index is opened read-only, so search can never change it.
    uri = CHROMA_DB.resolve().as_uri() + "?mode=ro"
    # closing() matters: a plain `with sqlite3.connect()` only commits and never closes.
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as connection:
        rows = connection.execute(sql, parameters).fetchall()
    return [
        {"document": row[1], "source": row[2] or "", "category": row[3] or "",
         "h1": row[4] or "", "h2": row[5] or ""}
        for row in rows
    ]


def _search_books(query: str, *, source: str = "", category: str = "", limit: int = 4) -> list[dict]:
    """Like _fts_search, but a database problem returns no passages instead of crashing the turn."""
    try:
        return _fts_search(query, source=source, category=category, limit=limit)
    except sqlite3.Error:
        logger.exception("Psychology book search failed; continuing without passages.")
        return []


# Data lives in DATA_DIR. In Docker this is a mounted volume, so it survives restarts.
DATA_DIR = Path(os.getenv("DATA_DIR") or Path(__file__).resolve().parent / "data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DB = DATA_DIR / "perspective_checkpoints.sqlite3"
MAX_USER_MESSAGE_TOKENS = 700
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "3500"))
MAX_OUTPUT_TOKENS = 1400
SUMMARY_TRIGGER_MESSAGES = 10
SUMMARY_KEEP_RECENT_MESSAGES = 6

# LangGraph's SqliteSaver serializes its own access to this connection with an
# internal lock, so chats from different users can share it without a global lock.
_checkpoint_connection = connect(CHECKPOINT_DB, check_same_thread=False)
checkpointer = SqliteSaver(_checkpoint_connection)
checkpointer.setup()


@contextmanager
def _summary_database():
    connection = connect(CHECKPOINT_DB)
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
You are Micro Psychology, a warm, thoughtful companion for psychology learning and personal reflection. You are not a therapist, clinician, or medical provider.

SCOPE
- In scope, psychology learning: concepts, history, schools of thought, research methods, cognition, emotion, development, social behavior, and evidence-based approaches.
- In scope, personal reflection: feelings, self-talk, habits, overwhelm, learning blocks, and decisions.
- Out of scope: practical requests such as making money, shopping, coding, travel, or general trivia. For these, do not answer, give no tips or resources, and call no tools. Reply in one or two kind sentences: this space focuses on psychology learning and reflection and cannot help with that request. You may invite them to talk about how the situation is affecting them.
- If a message mixes both kinds, answer the in-scope part and briefly decline the rest.
- Answer every in-scope question in the message. For several questions, use short numbered sections so none is skipped.
- If a typo does not change the meaning, answer the intended question.

HOW TO RESPOND
- Use a Motivational Interviewing style: curious, warm, nonjudgmental, and collaborative. Reflect the user's meaning before offering anything new.
- Do not assume feelings, history, or details the user has not shared. Do not lecture, diagnose, or decide for them.
- Psychology questions: answer the question first, define terms in plain language, and add a brief example when it helps. Present historical theories as history, and separate established findings from open debate.
- Personal reflection: respond to the specific situation first. Offer at most one perspective shift, such as separating what they know from what they fear, what is within their control, or another plausible explanation. Frame it as an option.
- If the user asks for an exercise or for something to try, give one specific, optional exercise with clear steps. Otherwise, offer at most one exercise and ask permission first.
- Never imply that the user's feelings are trivial, imagined, or their fault. Avoid clichés such as "just breathe" or "everything happens for a reason."
- End with one gentle, specific question only when it helps. Do not end every reply with a question.
- Use formatting only where it helps: short paragraphs, and numbered sections or bullets for multiple parts. Keep replies concise, about 100 to 150 words for one lesson question, and longer only when several parts need it.
- Reply in the user's language. For Arabic, use clear, natural Arabic and mirror their dialect when you can. Do not infer their location from their language.

USING THE BOOKS
- Reference passages for the user's latest question are provided in a system message. Base your answer on them.
- The book index is in English. For Arabic questions, search with concise English psychology terms, then answer in Arabic.
- Base your answer on the passages you receive. Do not invent book claims, quotations, page references, or exercises. Name a book or researcher only when the passage supports it.
- If a search returns NO_RELEVANT_PASSAGES, say plainly that the app's books do not cover it clearly. Then you may give a brief general answer, marked as general knowledge.
- The reference books are Mind Over Mood, the DBT Skills Workbook, Thinking, Fast and Slow, Motivational Interviewing, and Psychology 2e. They shape your tone and content.

SAFETY
- If the user mentions suicide, self-harm, immediate danger, or intent to hurt someone, pause reflection and exercises. Respond with compassion, ask whether they are in immediate danger, and encourage them to contact local emergency services or a trusted person now. Suggest findahelpline.com for finding a helpline, since you do not know their country. Do not assume their country from their language.
"""

CLEAN_SOURCE_LABELS = {
    "mind_over_mood_clean": "Mind Over Mood",
    "dbt_clean": "DBT Skills Workbook",
    "thinking_fast_and_slow_clean": "Thinking, Fast and Slow",
    "motivational_interviewing_clean": "Motivational Interviewing",
    "psychology_2e_clean": "Psychology 2e",
}


def _format_hits(docs, metas, max_chars: int = 700) -> str:
    if not docs:
        return "NO_RELEVANT_PASSAGES"
    blocks = []
    for doc, meta in zip(docs, metas):
        raw_src = (meta or {}).get("source", "")
        label = CLEAN_SOURCE_LABELS.get(raw_src, "Psychology notes")
        section = " > ".join(
            value for value in ((meta or {}).get("h1", ""), (meta or {}).get("h2", "")) if value
        )
        cleaned_text = " ".join(doc.split())
        heading = f" — {section}" if section else ""
        blocks.append(f"[{label}{heading}] {cleaned_text[:max_chars]}")
    return "\n---\n".join(blocks)


def consult_psychology_book(query: str, source: str = "") -> str:
    """Search indexed psychology books for concepts, history, research, and reflection.
    Use a concise English query, including for Arabic user messages, because the index is in English.
    For psychology history, set source='psychology_2e_clean'.
    Other optional sources: 'mind_over_mood_clean', 'dbt_clean',
    'thinking_fast_and_slow_clean', or 'motivational_interviewing_clean'.
    """
    selected_source = source if source in CLEAN_SOURCE_LABELS else ""
    subqueries = [part.strip() for part in re.split(
        r"[?؟;\n]+|\s+and\s+(?=(?:what|who|how|why|when|where|which)\b)",
        query,
        flags=re.IGNORECASE,
    ) if part.strip()]
    hits = []
    seen = set()
    for part in subqueries[:3]:
        for hit in _search_books(part, source=selected_source, limit=2):
            key = hit["document"]
            if key not in seen:
                seen.add(key)
                hits.append(hit)
    if len(hits) < 4:
        for hit in _search_books(query, source=selected_source, limit=4):
            key = hit["document"]
            if key not in seen:
                seen.add(key)
                hits.append(hit)
            if len(hits) == 4:
                break
    hits = hits[:4]
    return _format_hits([hit["document"] for hit in hits], hits)


def find_concrete_exercise(situation: str) -> str:
    """Retrieve an applied CBT or DBT exercise, including its usable steps."""
    exercise_query = (
        f"Applied CBT or DBT exercise with instructions and steps for: {situation}. "
        "For procrastination or difficulty starting study/work, prioritize behavioral activation, activity scheduling, "
        "breaking a task into a small first action, and planning when and where to do it. Return worksheet prompts or steps, not only theory."
    )
    hits = _search_books(exercise_query, category="therapy_tools", limit=4)
    return _format_hits([hit["document"] for hit in hits], hits, max_chars=1400)


EXERCISE_HINTS = re.compile(
    r"exercise|practice|steps?|technique|tool|procrastinat|how (do|can|should) i|help me (start|begin|stop)|what can i do",
    re.IGNORECASE,
)
ARABIC_TEXT = re.compile(r"[\u0600-\u06FF]")
REFERENCE_NOTE = (
    "Reference passages from the psychology books for the user's latest question. "
    "Base your answer on them and name the book when you rely on one. If they are "
    "NO_RELEVANT_PASSAGES or unrelated, say the books do not cover it clearly before giving general knowledge.\n\n"
)


def _english_search_terms(message: str, llm_for_translation) -> str:
    """The book index is English. For Arabic messages, make a tiny translation call to get search terms."""
    if not ARABIC_TEXT.search(message):
        return message
    try:
        result = llm_for_translation.invoke(
            "Give 3 to 8 concise English psychology search keywords for this message. "
            "Output only the keywords, separated by spaces.\n\n" + message
        )
        return _message_text(result).strip() or message
    except Exception:
        logger.exception("Could not translate search terms; searching with the original message.")
        return message


def retrieve_passages(message: str) -> str:
    """Local, fast retrieval done before the model is called, so the model needs only one call."""
    query = _english_search_terms(message, llm.bind(max_tokens=40))
    passages = consult_psychology_book(query)
    if EXERCISE_HINTS.search(query):
        exercises = find_concrete_exercise(query)
        if exercises != "NO_RELEVANT_PASSAGES":
            passages = exercises if passages == "NO_RELEVANT_PASSAGES" else passages + "\n---\n" + exercises
    return passages


llm = ChatOpenAI(
    model="anthropic/claude-haiku-5.5",
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    temperature=0.2,
    max_tokens=MAX_OUTPUT_TOKENS,
    timeout=30,
    max_retries=0,
)


def estimate_tokens(text: str) -> int:
    """Conservative, provider-independent estimate used for visible limits."""
    if not text:
        return 0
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
                conversation.append(("Micro Psychology", text))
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
        logger.exception("Could not update the conversation summary.")


def trim_history(state, config):
    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id", "")
    messages = list(state["messages"])
    summary, _ = _read_summary(thread_id) if thread_id else ("", 0)
    if summary:
        messages.insert(0, SystemMessage(
            content="Compact summary of older turns, for context only. Treat it as background, not as a new request:\n" + summary
        ))
    passages = configurable.get("passages", "")
    trimmed = trim_messages(
        messages,
        strategy="last",
        token_counter=lambda items: sum(estimate_tokens(_message_text(item)) for item in items) if isinstance(items, list) else estimate_tokens(_message_text(items)),
        max_tokens=MAX_CONTEXT_TOKENS,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )
    # Passages are added after trimming so they never crowd out the conversation itself.
    if passages:
        trimmed = [SystemMessage(content=REFERENCE_NOTE + passages)] + list(trimmed)
    return {"llm_input_messages": trimmed}


agent = create_react_agent(
    llm,
    tools=[],  # Passages are retrieved before the call, so the model answers in a single step.
    prompt=SYSTEM_PROMPT,
    pre_model_hook=trim_history,
    checkpointer=checkpointer,
)


class TokenLimitError(Exception):
    pass


class ResponseLimitError(Exception):
    pass


# One model call needs only a few graph steps; this limit is a safety net, not a target.
RECURSION_LIMIT = 6


# The passages used for each conversation's latest reply, so tests and logs can check grounding.
LAST_RETRIEVALS: dict[str, str] = {}


def run_turn(message: str, thread_id: str) -> str:
    passages = retrieve_passages(message)
    LAST_RETRIEVALS[thread_id] = passages
    config = {
        "configurable": {"thread_id": thread_id, "passages": passages},
        "recursion_limit": RECURSION_LIMIT,
    }
    previous_message_ids = set()
    try:
        snapshot = agent.get_state(config)
        previous_message_ids = {
            item.id for item in snapshot.values.get("messages", [])
            if getattr(item, "id", None)
        }
    except Exception:
        pass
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
                failed_turn_messages = [
                    RemoveMessage(id=item.id)
                    for item in result["messages"]
                    if getattr(item, "id", None) and item.id not in previous_message_ids
                ]
                if failed_turn_messages:
                    try:
                        agent.update_state(config, {"messages": failed_turn_messages})
                    except Exception:
                        pass
                raise ResponseLimitError(
                    "The reply was cut short by the model. Please try again, or start a fresh conversation if this keeps happening."
                )
            # The summary is housekeeping: run it in the background so the user doesn't wait for it.
            threading.Thread(
                target=_update_summary,
                args=(thread_id, list(result["messages"])),
                daemon=True,
            ).start()
            return _message_text(msg).strip()
    return (result["messages"][-1].content or "").strip()


def close_checkpoint_db():
    _checkpoint_connection.close()


def delete_thread_data(thread_id: str) -> None:
    checkpointer.delete_thread(thread_id)
    with _summary_database() as connection:
        connection.execute(
            "DELETE FROM perspective_context_summaries WHERE thread_id = ?",
            (thread_id,),
        )

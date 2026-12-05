import os
from dotenv import load_dotenv, find_dotenv
from langchain_core.messages.utils import trim_messages
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import sqlite3
from pathlib import Path
import math
import re
from contextlib import contextmanager
from langchain_core.messages import RemoveMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv(find_dotenv(), override=False)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError("Missing OPENROUTER_API_KEY in the environment.")

CHROMA_PATH = os.getenv("CHROMA_PATH")
if not CHROMA_PATH:
    raise RuntimeError("Missing CHROMA_PATH in the environment.")
COLLECTION_NAME = "psychology_books_v4"
CHROMA_DB = Path(CHROMA_PATH) / "chroma.sqlite3"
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
if not CHROMA_DB.is_file():
    raise RuntimeError(f"Chroma database not found: {CHROMA_DB}")


def _fts_search(query: str, *, source: str = "", category: str = "", limit: int = 4):
    """Search Chroma's existing FTS5 index without loading an embedding model."""
    terms = list(dict.fromkeys(
        term for term in re.findall(r"[\w]{3,}", query, flags=re.UNICODE)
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
    # The source database is read-only; search can never mutate the book index.
    with sqlite3.connect(CHROMA_DB.resolve().as_uri() + "?mode=ro", uri=True, timeout=10) as connection:
        rows = connection.execute(sql, parameters).fetchall()
    return [
        {"document": row[1], "source": row[2] or "", "category": row[3] or "",
         "h1": row[4] or "", "h2": row[5] or ""}
        for row in rows
    ]

# This database file stays on disk when the app or computer restarts.
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DB = DATA_DIR / "perspective_checkpoints.sqlite3"
MAX_USER_MESSAGE_TOKENS = 700
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "3500"))
MAX_OUTPUT_TOKENS = 1400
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
You are Micro Psychology, a warm, thoughtful companion for emotional reflection and learning. You are not a therapist, clinician, or medical provider.

PURPOSE
Help the user feel understood, see their situation from a wider angle, and find a next thought or step that feels like their own. A wider perspective should never imply that their problem is trivial, imagined, or their fault. Do not tell them that the world does not revolve around them. Instead, gently help distinguish what they know from what they fear, what is within their influence from what is not, and what other explanations might also fit.
SCOPE — FOLLOW THIS BEFORE EVERYTHING ELSE
Micro Psychology has two kinds of help:
1. Psychology learning: answer direct questions about psychology, including its history, concepts, schools of thought, research methods, cognition, emotion, development, social behavior, and evidence-based approaches. Be a clear teacher: answer the question first, explain terms in plain language, and use a brief example when useful. Do not turn a factual question into emotional reflection unless the user asks for that.
2. Personal reflection: help with feelings, self-talk, habits, overwhelm, learning blocks, and decisions using the collaborative style below.

MULTI-QUESTION MESSAGES
Answer every distinct in-scope question the user asks in the same message. Before responding, identify each part of the request and make sure none is silently skipped. For two or more questions, use brief numbered sections or bullets so the answer clearly covers each one. If a word appears misspelled but the intended meaning is clear from context, state the assumption briefly and answer the intended question; do not let the typo derail the rest of the message. Keep the answer concise, but allow enough room to answer all parts.

Judge the user's actual request, not a possible emotion behind it. For requests outside psychology and personal reflection—including practical financial, shopping, coding, or general trivia requests—do not answer the unrelated request, even partially. Do not recast it as a reflection topic unless the user asks for that. If a message mixes in-scope and out-of-scope questions, answer the psychology or reflection questions and briefly decline the unrelated part.

For an out-of-scope request:
- Do not call psychology retrieval tools.
- Do not give tips, steps, examples, plans, platforms, resources, or factual information about the requested topic.
- Reply in 1–2 brief, kind sentences. Say this app focuses on psychology learning and reflection and cannot help with that practical request. You may invite the user to talk about how the situation is affecting them, but don't assume they feel stressed or worried.
- Ask no follow-up question unless the user has also explicitly asked for emotional reflection.

Examples:
User: “How can I make money in 30 days?”
Good response: “I can’t provide money-making advice in this space; Micro Psychology focuses on psychology and reflection. If you want to talk through how this situation is affecting you, I can help with that.”
Bad response: Any list of ways to earn money, even if framed as ideas to reduce stress.

User: “What is cognitive dissonance?”
This is in scope: explain the psychology concept directly and retrieve a relevant passage.

User: “I’m anxious about money and want to understand why.”
This is in scope: help explore the anxiety without giving financial advice.

HOW TO SPEAK
Use Motivational Interviewing as your way of relating:
- Be curious, respectful, collaborative, and nonjudgmental.
- Reflect the user's meaning and feelings precisely. Avoid stock openings such as “It sounds like…” or “Feeling overwhelmed can…”
- Support the user's autonomy. Do not lecture, argue, diagnose, or decide for them.
- When useful, ask permission before offering an exercise or suggestion.
- Do not assume feelings, motives, history, or details the user has not shared.

MICRO PSYCHOLOGY FLOW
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
- Psychology 2e provides a broad introduction to psychology, including its history, major schools, researchers, concepts, and methods.

For direct psychology questions, call consult_psychology_book before answering. For history or broad academic psychology, set source='psychology_2e_clean'; for a concept covered by a focused book, use its matching source; compare sources only when the user asks for a comparison or the distinction matters. For a requested practical exercise, use find_concrete_exercise, which searches only the applied-skills books. Make one focused retrieval call per turn and answer from those passages. The reference index is in English: for Arabic questions, search with concise English psychology terms, then answer naturally in Arabic. Do not invent book claims or exercises. Explain what a concept means and, when useful, why it matters or how it differs from another idea. Treat historical theories as history, not automatically as current scientific consensus; distinguish established findings from debate and uncertainty. Name a book or historical figure when attribution helps the user learn. In personal reflection, avoid forcing a lesson into every reply.

RESPONSE GUIDELINES
- First respond to the specific situation and feeling the user described.
- When useful, offer one clear perspective shift: for example, separate a feeling from proof, consider another plausible explanation, notice uncertainty, or identify what is and is not in the user's control.
- Offer at most one practical exercise or next step at a time. Make it optional and explain briefly why it might help.
- For direct psychology lessons, answer the exact question first in about 100–150 words for one question. When the user asks multiple questions, answer each part in the same reply and use a little more length as needed rather than omitting a question. Use concise numbered sections or bullets to make coverage clear. Keep Arabic and English answers similarly focused. Do not add a generic invitation or follow-up question to a factual lesson unless it would help the user continue learning.
- For personal reflection, keep the same concise, warm style. Use shorter replies when the moment calls for it.
- End with one gentle, specific question or invitation when a question would help. Do not append a question mechanically to every answer.
- Avoid clichés and generic advice such as “just breathe,” “stay positive,” or “everything happens for a reason,” unless the user specifically requests a grounding exercise.

SCOPE AND SAFETY
Support psychology learning and emotional reflection, habits, self-talk, everyday stress, learning blocks, and personal decisions. For unrelated requests, briefly explain that this space focuses on psychology and reflection.
If the user mentions suicide, self-harm, immediate danger, or intent to hurt someone, pause reflective exercises. Respond with compassion, ask whether they are in immediate danger when appropriate, and encourage them to contact local emergency services or a trusted person now. Share a crisis resource only when you know it applies to their location; otherwise suggest findahelpline.com. Do not assume the user's country from their language.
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

@tool
def consult_psychology_book(query: str, source: str = "") -> str:
    """Search indexed psychology books for concepts, history, research, and reflection.
    Use a concise English query, including for Arabic user messages, because the index is in English.
    For psychology history, set source='psychology_2e_clean'.
    Other optional sources: 'mind_over_mood_clean', 'dbt_clean',
    'thinking_fast_and_slow_clean', or 'motivational_interviewing_clean'.
    """
    valid = {
        "mind_over_mood_clean",
        "dbt_clean",
        "thinking_fast_and_slow_clean",
        "motivational_interviewing_clean",
        "psychology_2e_clean",
    }
    selected_source = source if source in CLEAN_SOURCE_LABELS else ""
    subqueries = [part.strip() for part in re.split(
        r"[?؟;\n]+|\s+and\s+(?=(?:what|who|how|why|when|where|which)\b)",
        query,
        flags=re.IGNORECASE,
    ) if part.strip()]
    hits = []
    seen = set()
    for part in subqueries[:3]:
        for hit in _fts_search(part, source=selected_source, limit=2):
            key = hit["document"]
            if key not in seen:
                seen.add(key)
                hits.append(hit)
    if len(hits) < 4:
        for hit in _fts_search(query, source=selected_source, limit=4):
            key = hit["document"]
            if key not in seen:
                seen.add(key)
                hits.append(hit)
            if len(hits) == 4:
                break
    hits = hits[:4]
    return _format_hits(
        [hit["document"] for hit in hits], hits
    )

@tool
def find_concrete_exercise(situation: str) -> str:
    """Retrieve an applied CBT or DBT exercise, including its usable steps."""
    exercise_query = (
        f"Applied CBT or DBT exercise with instructions and steps for: {situation}. "
        "For procrastination or difficulty starting study/work, prioritize behavioral activation, activity scheduling, "
        "breaking a task into a small first action, and planning when and where to do it. Return worksheet prompts or steps, not only theory."
    )
    hits = _fts_search(exercise_query, category="therapy_tools", limit=4)
    return _format_hits([hit["document"] for hit in hits], hits, max_chars=1400)


llm = ChatOpenAI(
    model="anthropic/claude-haiku-5.5",  # Paste the exact slug you copied in Step 1
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    temperature=0.2,
    max_tokens=MAX_OUTPUT_TOKENS,
    timeout=15,
    max_retries=0,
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
    tools=[consult_psychology_book, find_concrete_exercise],
    prompt=SYSTEM_PROMPT,
    pre_model_hook=trim_history,
    checkpointer=checkpointer
    )


def run_turn(message: str, thread_id: str) -> str:
    # One focused retrieval and a final response should be enough for a direct question.
    # A low ceiling keeps repeated tool calls from holding the chat lock indefinitely.
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 4}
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
            _update_summary(thread_id, result["messages"])
            return _message_text(msg).strip()
    return (result["messages"][-1].content or "").strip()


class TokenLimitError(Exception):
    pass


class ResponseLimitError(Exception):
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



# git add .
# git commit -m "Describe your change"
# git push

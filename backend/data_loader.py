import json
import re
from dataclasses import dataclass

from config import CONVERSATIONS_PATH, MAX_CHUNK_CHARS

URL_RE = re.compile(r"https?://\S+")
QUOTE_SPLIT_RE = re.compile(
    r"\r?\n\s*(On .{0,100}wrote:|-{2,}\s*Original Message\s*-{2,}|Em .{0,100}escreveu:)",
    re.IGNORECASE,
)
QUOTE_LINE_RE = re.compile(r"^\s*>+.*$", re.MULTILINE)
WHITESPACE_RE = re.compile(r"[ \t]+")
BLANK_LINES_RE = re.compile(r"\n\s*\n+")


def clean_message(text: str) -> str:
    """Strip quoted reply history, tracking URLs, and excess whitespace from a raw email body."""
    if not text:
        return ""
    text = QUOTE_SPLIT_RE.split(text, maxsplit=1)[0]
    text = QUOTE_LINE_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = WHITESPACE_RE.sub(" ", text)
    text = BLANK_LINES_RE.sub("\n", text)
    return text.strip()


@dataclass
class Chunk:
    thread_id: str
    subject: str
    customer: str
    chunk_index: int
    text: str


def load_threads() -> list[dict]:
    with open(CONVERSATIONS_PATH, encoding="utf-8") as f:
        return json.load(f)


def thread_to_lines(thread: dict) -> list[str]:
    lines = []
    for m in thread.get("messages", []):
        cleaned = clean_message(m.get("text", ""))
        if not cleaned:
            continue
        role = m.get("role", "unknown")
        date = m.get("date", "")
        lines.append(f"[{role} | {date}]\n{cleaned}")
    return lines


def chunk_thread(thread: dict, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Pack a thread's cleaned messages into chunks under max_chars, splitting on message
    boundaries so a single message is never cut mid-sentence."""
    header = f"Subject: {thread.get('subject', '')}\n"
    lines = thread_to_lines(thread)

    chunks: list[Chunk] = []
    buf = header
    for line in lines:
        if len(buf) + len(line) + 1 > max_chars and buf != header:
            chunks.append(_make_chunk(thread, len(chunks), buf))
            buf = header
        buf += line + "\n"
    if buf.strip() != header.strip():
        chunks.append(_make_chunk(thread, len(chunks), buf))

    if not chunks:
        chunks.append(_make_chunk(thread, 0, header))
    return chunks


def _make_chunk(thread: dict, index: int, text: str) -> Chunk:
    return Chunk(
        thread_id=thread["threadId"],
        subject=thread.get("subject", ""),
        customer=thread.get("customer", ""),
        chunk_index=index,
        text=text.strip(),
    )


def build_all_chunks() -> list[Chunk]:
    threads = load_threads()
    chunks: list[Chunk] = []
    for thread in threads:
        chunks.extend(chunk_thread(thread))
    return chunks

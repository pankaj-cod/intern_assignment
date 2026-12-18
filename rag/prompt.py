"""Prompt text and citation parsing for the /ask endpoint."""

import re

from rag.documents import build_context_block

SYSTEM_PROMPT = """You answer questions about a Netflix catalogue (titles added up to early 2020).
Rules:
- Use ONLY the catalogue entries given in the user message. Never use outside knowledge
  about titles, and never mention a title that is not in the entries.
- Every time you mention a title, put its id in square brackets right after it,
  exactly as given, e.g. "Some Title [12345678]".
- If none of the entries fit the question, reply with exactly: NO_MATCH
- Be concise: recommend at most 5 titles, one short sentence each on why it fits."""

NO_MATCH_TOKEN = "NO_MATCH"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def build_user_prompt(question: str, titles: list[dict]) -> str:
    """Put the retrieved titles first, then the question, so the question is read last."""
    context = "\n\n".join(build_context_block(t) for t in titles)
    return f"Catalogue entries:\n\n{context}\n\nQuestion: {question}"


def extract_citations(answer: str) -> list[str]:
    """All [show_id] citations in the answer, de-duplicated, in order of first appearance."""
    return list(dict.fromkeys(CITATION_PATTERN.findall(answer)))

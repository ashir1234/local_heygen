"""Script text -> TTS chunks.

One chunk per paragraph (paragraphs are separated by blank lines), so the TTS model sees whole thoughts and keeps
its intonation across sentences. Paragraphs longer than max_chars are split at sentence ends into pieces of at
most max_chars (a single sentence longer than that stays whole).
"""
import re

SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def split_script(text, max_chars):
    """Returns [(chunk_text, ends_paragraph), ...]."""
    chunks = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = " ".join(para.split())
        if not para:
            continue
        pieces, current = [], ""
        for sentence in SENTENCE_END.split(para):
            if current and len(current) + 1 + len(sentence) > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        pieces.append(current)
        chunks += [(p, i == len(pieces) - 1) for i, p in enumerate(pieces)]
    return chunks

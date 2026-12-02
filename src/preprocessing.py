"""Text cleaning utilities for the cyberbullying classifier."""
import re
import html

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")

def clean_text(value: object) -> str:
    """Normalize a comment without removing negation words such as 'not'."""
    text = html.unescape(str(value)).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("#", "")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)  # soften elongated characters
    text = re.sub(r"[^a-z\s']", " ", text)
    return SPACE_RE.sub(" ", text).strip()

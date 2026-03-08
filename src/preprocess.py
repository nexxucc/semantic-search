import logging
import re
from typing import List, Tuple

from sklearn.datasets import fetch_20newsgroups

from src.config import MIN_CLEANED_TEXT_LENGTH

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    text = re.sub(r'[\w.+-]+@[\w-]+\.[\w.-]+', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'^[-=*#]{3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()


def load_dataset() -> Tuple[List[str], List[int], List[str]]:
    logger.info("Loading 20 Newsgroups dataset...")

    data = fetch_20newsgroups(
        subset='all',
        remove=('headers', 'footers', 'quotes'),
    )

    texts: List[str] = []
    labels: List[int] = []
    original_count = len(data.data)

    for raw_text, label in zip(data.data, data.target):
        cleaned = clean_text(raw_text)
        if len(cleaned) >= MIN_CLEANED_TEXT_LENGTH:
            texts.append(cleaned)
            labels.append(int(label))

    discarded = original_count - len(texts)
    logger.info("  Loaded   : %d documents", len(texts))
    logger.info("  Discarded: %d (too short / empty after cleaning)", discarded)
    logger.info("  Categories (%d): %s", len(data.target_names), data.target_names)

    return texts, labels, list(data.target_names)

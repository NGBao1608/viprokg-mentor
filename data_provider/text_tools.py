"""Label-leak measurement: does label(t) occur verbatim in text(h)?

Every rate comes with a shuffled control (h paired with a random other t') to give the chance
floor; the real gain is real rate minus shuffled rate. Without the control the numbers are
meaningless, since the part predictable by construction must be removed.
"""

from __future__ import annotations

import os
import re
import urllib.parse


from args import EXTERNAL_DIR, RESULTS_DIR

EXT_DIR = str(EXTERNAL_DIR)
TOKENS_DIR = os.path.join(EXT_DIR, "tokens")
OUT_DIR = str(RESULTS_DIR / "lexical")
DATASETS = ["MKG-W", "MKG-Y", "DB15K"]
SHUFFLE_SEED = 42
N_SHUFFLES = 3  # number of shuffles, averaged


def normalize_words(s: str) -> list[str]:
    """Lower-cased word list without punctuation; the same function is used for labels and text."""
    s = urllib.parse.unquote(s)
    s = re.sub(r"[^0-9a-zA-Z\u00c0-\u024f]+", " ", s).lower()
    return s.split()


# `normalize_words` only keeps characters up to U+024F, so it drops most Vietnamese diacritic
# letters (Latin Extended Additional, U+1EA0-U+1EF9), so a label such as 'Ha Noi' written with its
# tone marks is split into one-letter pieces around the marked vowels. For
# Vietnamese data that would shred labels and text into one-character pieces and fill the mention
# edges with false positives while the output still looks valid. A separate function is provided
# for Vietnamese. Do NOT change `normalize_words`: it fixes the mention-edge files already
# reported.
def normalize_words_vi(s: str) -> list[str]:
    """Like `normalize_words` but keeps every Unicode word character.

    Uses `\\w` with the UNICODE flag instead of listing code ranges.
    A two-syllable Vietnamese name stays two words, tone marks included.
    """
    s = urllib.parse.unquote(s)
    s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE).replace("_", " ").lower()
    return s.split()


def label_from_key(dataset: str, key: str, links: dict[str, str]) -> str:
    """Derive the text label of an entity from its entity2id key (each dataset has its own form)."""
    if dataset == "MKG-Y":
        return key
    if dataset == "DB15K":
        return key.strip("<>").rsplit("/", 1)[-1]
    return links.get(key, "").rsplit("/", 1)[-1]  # MKG-W: QID -> DBpedia


def contains_label(words: list[str], labels: list[str]) -> bool:
    """The label occurs verbatim (contiguous, on word boundaries) in the sentence."""
    if not labels or not words:
        return False
    n = len(labels)
    return any(words[i : i + n] == labels for i in range(len(words) - n + 1))

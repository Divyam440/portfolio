"""BM25 keyword search, written by hand.

A chunk scores higher when it contains the question's words, with three rules:
  1. Rare words count more than common ones (IDF).
  2. Repeating a word helps less each time (K1).
  3. Long chunks get no unfair advantage (B).
"""
import math
import re
from collections import Counter

K1 = 1.5   # how quickly repeated words stop adding score
B = 0.75   # how strongly to adjust for chunk length (0 = not at all, 1 = fully)

STOPWORDS = set("""a an and are as at be been by can could did do does for from had has have he her
him his how i in is it its me my of on or she so tell than that the their them there these they this
to us was we were what when where which who whom why will with would you your about divyam joshi""".split())


def stem(word: str) -> str:
    """Cut common endings so 'studied' and 'study', or 'works' and 'worked', match."""
    if len(word) > 4 and word.endswith(("ied", "ies")):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed") and not word.endswith("eed"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def tokenize(text: str) -> list[str]:
    """'Which databases?' -> ['databas']: lowercase, drop filler words, cut endings."""
    text = re.sub(r"\.js\b", "", text.lower())   # so "React" matches "React.js"
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)
    return [stem(w) for w in words if w not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str]):
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.lengths)
        containing = Counter(word for doc in self.docs for word in doc)
        n = len(texts)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in containing.items()}

    def scores(self, question: str) -> list[float]:
        """One score per chunk. 0 means no words in common."""
        words = tokenize(question)
        result = []
        for doc, length in zip(self.docs, self.lengths):
            length_factor = K1 * (1 - B + B * length / self.avg_length)
            result.append(sum(
                self.idf[w] * doc[w] * (K1 + 1) / (doc[w] + length_factor)
                for w in words if w in doc
            ))
        return result

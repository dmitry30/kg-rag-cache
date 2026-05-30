from __future__ import annotations

import re


class Anonymizer:
    """Replaces entity names with opaque identifiers (ENT_0, ENT_1, ...).

    Modes:
      hard — anonymize all entities in entity list
      soft — anonymize only proper nouns (start with uppercase)
      none — no anonymization (baseline / debug)

    NER backends (for finding additional entities in L2 texts):
      none    — only apply known entity list
      natasha — use Natasha library for Russian NER (requires: pip install natasha)
      spacy   — use spaCy Russian model (requires: pip install spacy + ru_core_news_sm)
    """

    def __init__(
        self,
        entities: list[str],
        mode: str = "hard",
        ner_backend: str = "none",
    ) -> None:
        self._mode = mode
        self._ner_backend = ner_backend
        self._ner_model: object = None

        if mode == "none":
            filtered: list[str] = []
        elif mode == "soft":
            filtered = [e for e in entities if e and e[0].isupper()]
        else:  # hard
            filtered = list(entities)

        # Skip entities shorter than 4 chars — they match prepositions and common words
        sorted_entities = sorted(
            (e for e in set(filtered) if e.strip() and len(e.strip()) >= 4),
            key=len,
            reverse=True,
        )
        self._to_anon: dict[str, str] = {
            e: f"ENT_{i}" for i, e in enumerate(sorted_entities)
        }
        self._to_real: dict[str, str] = {v: k for k, v in self._to_anon.items()}

        if ner_backend == "natasha":
            self._init_natasha()
        elif ner_backend == "spacy":
            self._init_spacy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def anonymize(self, text: str) -> str:
        """Apply entity map to text (string replacement)."""
        if self._mode == "none":
            return text
        result = text
        for real, anon in self._to_anon.items():
            result = re.sub(re.escape(real), anon, result, flags=re.IGNORECASE)
        # Strip Russian declension suffixes left after substitution: "ENT_0а" → "ENT_0"
        result = re.sub(r'(ENT_\d+)[а-яёА-ЯЁ]+', r'\1', result)
        return result

    def anonymize_text(self, text: str) -> str:
        """Anonymize L2 document text: apply entity map + NER for new entities."""
        if self._mode == "none":
            return text

        if self._ner_backend != "none":
            new_spans = self._ner(text)
            for span in sorted(new_spans, key=len, reverse=True):
                span_l = span.lower()
                already_known = any(
                    span_l == k.lower() or span_l in k.lower() or k.lower() in span_l
                    for k in self._to_anon
                )
                if not already_known and span.strip():
                    new_code = f"ENT_{len(self._to_anon)}"
                    self._to_anon[span] = new_code
                    self._to_real[new_code] = span

        return self.anonymize(text)

    def deanonymize(self, text: str) -> str:
        for anon in sorted(self._to_real, key=len, reverse=True):
            text = text.replace(anon, self._to_real[anon])
        return text

    @property
    def mapping(self) -> dict[str, str]:
        return dict(self._to_anon)

    # ------------------------------------------------------------------
    # NER backends
    # ------------------------------------------------------------------

    def _ner(self, text: str) -> list[str]:
        if self._ner_backend == "natasha":
            return self._ner_natasha(text)
        if self._ner_backend == "spacy":
            return self._ner_spacy(text)
        return []

    def _init_natasha(self) -> None:
        try:
            from natasha import NewsEmbedding, NewsNERTagger, Segmenter
            segmenter = Segmenter()
            emb = NewsEmbedding()
            tagger = NewsNERTagger(emb)
            self._ner_model = (segmenter, tagger)
        except ImportError:
            print("Warning: natasha not installed, falling back to no NER. pip install natasha")
            self._ner_backend = "none"

    def _ner_natasha(self, text: str) -> list[str]:
        if self._ner_model is None:
            return []
        from natasha import Doc
        segmenter, tagger = self._ner_model
        doc = Doc(text)
        doc.segment(segmenter)
        doc.tag_ner(tagger)
        return [span.text for span in doc.spans]

    def _init_spacy(self) -> None:
        try:
            import spacy
            self._ner_model = spacy.load("ru_core_news_sm")
        except (ImportError, OSError):
            print("Warning: spaCy ru_core_news_sm not found, falling back to no NER.")
            self._ner_backend = "none"

    def _ner_spacy(self, text: str) -> list[str]:
        if self._ner_model is None:
            return []
        doc = self._ner_model(text)
        return [ent.text for ent in doc.ents]

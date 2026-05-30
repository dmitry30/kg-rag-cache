from __future__ import annotations

import json

from .llm_client import BaseLLMClient
from .models import Triple

_PROMPT = """\
Извлеки фактические утверждения из текста в виде структурированных троек.

ЯЗЫК: Все поля (subject, relation, object) ТОЛЬКО на русском языке.

Текст:
{text}

Правила:
- Каждая тройка: (субъект, связь, объект)
- Субъект и объект — ТОЛЬКО собственные имена: персоны, организации, места, произведения, продукты. НЕ используй нарицательные слова ("картина", "заказчик", "вариант").
- НИКОГДА не используй составную фразу как субъект. Плохо: "Генеральный директор Сбербанка". Хорошо: субъект="Сбербанк", связь="генеральный директор", объект="Герман Греф"
- Связь — короткий глагол или именная группа, описывающая отношение
- Только конкретные, проверяемые факты. НЕ включай описания местоположения ("в 17 км к западу от...").
- Нормализуй имена (полные имена, не местоимения)
- Максимум 8 троек
- Оцени уверенность каждой тройки (confidence) от 0.0 до 1.0

Верни только валидный JSON без объяснений:
{{"triples": [{{"subject": "...", "relation": "...", "object": "...", "confidence": 0.9}}]}}
"""

_PROMPT_QA = """\
Вопрос: {question}
Ответ: {answer}

Сформулируй 1-2 тройки (субъект, отношение, объект) которые кодируют этот факт.
Субъект и объект — собственные имена из вопроса и ответа.

Верни только валидный JSON:
{{"triples": [{{"subject": "...", "relation": "...", "object": "...", "confidence": 0.95}}]}}
"""

_PROMPT_QUESTION_AWARE = """\
Текст:
{text}

Вопрос на который нужно найти ответ:
{question}

Извлеки из текста 1-3 тройки (субъект, отношение, объект) которые НАПРЯМУЮ помогают ответить на вопрос выше.

ЯЗЫК: только русский.
Правила:
- Субъект и объект — ТОЛЬКО собственные имена: персоны, организации, места, произведения. НЕ используй нарицательные слова.
- Если в тексте есть прямой ответ на вопрос — сформулируй тройку которая его содержит.
- Если прямого ответа нет — верни пустой список.
- Нормализуй имена (полная форма, именительный падеж).
- Оцени уверенность (confidence) от 0.0 до 1.0.

Верни только валидный JSON:
{{"triples": [{{"subject": "...", "relation": "...", "object": "...", "confidence": 0.9}}]}}
"""


class TripleExtractor:
    """Extracts (subject, relation, object) triples with confidence from text via LLM."""

    def __init__(self, llm: BaseLLMClient) -> None:
        self._llm = llm

    def _parse_triples(self, raw: str) -> list[Triple]:
        try:
            start = raw.index("{")
            end = raw.rindex("}") + 1
            data = json.loads(raw[start:end])
            triples = []
            for t in data.get("triples", []):
                if not all(k in t for k in ("subject", "relation", "object")):
                    continue
                subj = str(t["subject"]).strip()
                rel = str(t["relation"]).strip()
                obj = str(t["object"]).strip()
                confidence = float(t.get("confidence", 0.7))
                confidence = max(0.0, min(1.0, confidence))
                if subj and rel and obj and len(subj) >= 2 and len(obj) >= 2:
                    triples.append(Triple(subject=subj, relation=rel, object=obj, confidence=confidence))
            return triples
        except (ValueError, json.JSONDecodeError, KeyError):
            return []

    def extract(self, text: str) -> list[Triple]:
        if not text.strip():
            return []
        raw = self._llm.complete(_PROMPT.format(text=text[:3000]))
        return self._parse_triples(raw)

    def extract_for_question(self, text: str, question: str) -> list[Triple]:
        """Question-aware extraction: focus on triples that answer the specific question."""
        if not text.strip():
            return []
        raw = self._llm.complete(
            _PROMPT_QUESTION_AWARE.format(text=text[:3000], question=question)
        )
        return self._parse_triples(raw)

    def extract_from_qa(self, question: str, answer: str) -> list[Triple]:
        """Create triples directly from a Q&A pair. Faster and more relevant than paragraph extraction."""
        if not question.strip() or not answer.strip() or answer.upper() == "UNKNOWN":
            return []
        raw = self._llm.complete(_PROMPT_QA.format(question=question, answer=answer))
        return self._parse_triples(raw)

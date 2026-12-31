"""Optional answer providers with content-addressed generation caching."""
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter

from src.retrieval.baselines import STOP_WORDS, token_count
from src.retrieval.lexical import tokenize
from .prompts import answer_prompt

PROVIDERS = ("extractive", "local-hf", "gemini")


def extractive_answer(question, context):
    """Debugging baseline that selects a span from an evidence sentence."""
    query = {t for t in tokenize(question) if t not in STOP_WORDS}
    kind = ("number" if re.search(r"\b(how many|how much|number of)\b", question, re.I)
            else "date" if re.search(r"\b(when|what year|which year)\b", question, re.I)
            else "name")
    # Source IDs are metadata and should never be selected as answers.
    text = re.sub(r"\[p_[0-9a-f]{64}\]", "", context)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    candidates = []
    patterns = {
        "number": r"\b\d[\d,]*(?:\.\d+)?\b",
        "date": r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
                r"(?:\s+\d{1,2}(?:,?\s+\d{4})?)?|\b(?:1[0-9]{3}|20[0-9]{2})\b",
        "name": r"\b[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,4}",
    }
    for position, sentence in enumerate(sentences):
        words = set(tokenize(sentence))
        overlap = len(query & words) / max(1, len(query))
        for match in re.finditer(patterns[kind], sentence):
            span = match.group().strip()
            if span.casefold() in STOP_WORDS or span.casefold() in question.casefold():
                continue
            candidates.append((overlap, -position, len(span.split()), span))
    if candidates:
        return max(candidates)[-1]
    return "Insufficient evidence"


class AnswerGenerator:
    def __init__(self, provider, config, cache_dir=None):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider: {provider}")
        self.provider, self.config = provider, config
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.client = self.pipeline = None

    def _settings(self):
        return self.config.get("local_hf", {}) if self.provider == "local-hf" else (
            self.config.get("gemini", {}) if self.provider == "gemini" else {"version": 1})

    def generate(self, question, context):
        start = perf_counter()
        prompt = answer_prompt(question, context)
        settings = self._settings()
        key = hashlib.sha256(json.dumps({"provider": self.provider, "settings": settings,
                                          "prompt": prompt}, sort_keys=True).encode()).hexdigest()
        path = self.cache / f"{key}.json" if self.cache else None
        if path and path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            result.update({"cache_hit": True, "generation_seconds": perf_counter() - start,
                           "actual_api_cost": 0.0})
            return result
        if self.provider == "extractive":
            answer = extractive_answer(question, context)
            input_tokens, output_tokens, cost = token_count(prompt), token_count(answer), 0.0
        elif self.provider == "local-hf":
            if self.pipeline is None:
                from transformers import pipeline
                self.pipeline = pipeline(settings["task"], model=settings["model"],
                    revision=settings.get("revision"), device=-1)
            kwargs = {"max_new_tokens": settings["max_new_tokens"], "do_sample": False}
            if settings["task"] == "text-generation":
                kwargs["return_full_text"] = False
            answer = self.pipeline(prompt, **kwargs)[0]["generated_text"].strip()
            input_tokens, output_tokens, cost = token_count(prompt), token_count(answer), 0.0
        else:
            if self.client is None:
                key_value = os.environ.get("GEMINI_API_KEY")
                if not key_value:
                    raise ValueError("GEMINI_API_KEY is required for the Gemini provider")
                from google import genai
                self.client = genai.Client(api_key=key_value)
            response = self.client.models.generate_content(
                model=settings["model"], contents=prompt,
                config={"max_output_tokens": settings["max_output_tokens"], "temperature": 0})
            answer = (response.text or "").strip()
            usage = response.usage_metadata
            input_tokens = getattr(usage, "prompt_token_count", None)
            output_tokens = getattr(usage, "candidates_token_count", None)
            in_rate, out_rate = settings.get("input_cost_per_million"), settings.get("output_cost_per_million")
            cost = ((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
                    if None not in (input_tokens, output_tokens, in_rate, out_rate) else None)
        elapsed = perf_counter() - start
        result = {"answer": answer, "input_tokens": input_tokens, "output_tokens": output_tokens,
                  "estimated_api_cost": cost, "original_generation_seconds": elapsed}
        if path:
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return {**result, "cache_hit": False, "generation_seconds": elapsed, "actual_api_cost": cost}

"""Batch spaCy named entity extraction."""
from .normalization import normalize_entity


class EntityExtractor:
    def __init__(self, model="en_core_web_sm", labels=None):
        import spacy
        self.nlp = spacy.load(model, disable=["parser", "tagger", "lemmatizer"])
        self.labels = set(labels) if labels else None

    def _entities(self, doc):
        return sorted({normalize_entity(ent.text) for ent in doc.ents
                       if (not self.labels or ent.label_ in self.labels)
                       and normalize_entity(ent.text)})

    def extract(self, text):
        return self._entities(self.nlp(text))

    def batch(self, texts, batch_size=64):
        return [self._entities(doc) for doc in self.nlp.pipe(texts, batch_size=batch_size)]

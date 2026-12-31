"""One prompt format shared by every retrieval strategy."""


def answer_prompt(question, context):
    return ("Answer the question using the evidence below. Give only the concise answer. "
            "If the evidence is insufficient, answer 'Insufficient evidence'.\n\n"
            f"Question: {question}\n\nEvidence:\n{context}\n\nAnswer:")

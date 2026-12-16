import math
import re
import string
from collections import Counter

EXTRACTION = (
    "You are an information extraction assistant. Your task is to read the {source} below and extract key "
    "information that is most useful for accurately answering the given question.\n\n"
    "# Input Question\n{question}\n\n# {header}\n{memory}\n\n"
    "Using no more than {k} tokens, extract the most relevant information from the {short} above that will "
    "help answer the question effectively."
)


def answer_span(text):
    return re.split(r"answer:", text, flags=re.IGNORECASE)[-1].strip()


def normalize(text):
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction, gold):
    pred, ref = normalize(prediction), normalize(gold)
    if (pred in ("yes", "no", "noanswer") or ref in ("yes", "no", "noanswer")) and pred != ref:
        return 0.0
    common = sum((Counter(pred.split()) & Counter(ref.split())).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred.split()), common / len(ref.split())
    return 2 * precision * recall / (precision + recall)


def bleu1(prediction, gold):
    pred, ref = normalize(prediction).split(), normalize(gold).split()
    if not pred or not ref:
        return 0.0
    overlap = sum((Counter(pred) & Counter(ref)).values()) or 0.1
    return min(1.0, math.exp(1 - len(ref) / len(pred))) * overlap / len(pred)


class Task:
    system = "You are a helpful assistant. Answer questions based on the provided documents."
    source, header, short = "reference documents", "Reference Documents", "documents"
    metric = "f1"
    answer_format = "the final answer as a short phrase in the form \"Answer: <answer>\""

    def format_doc(self, index, doc):
        return f"[{index}] Title: {doc['title']}\nText: {doc['text']}"

    def memory(self, contexts):
        return "\n\n".join(self.format_doc(i, doc) for i, doc in enumerate(contexts, 1))

    def instruction(self):
        return (f"First write one or two sentences of reasoning about the relevant {self.short}, "
                f"then on a new line give {self.answer_format}.")

    def user(self, question, memory):
        return f"{memory}\n\nQuestion: {question}\n{self.instruction()}"

    def messages(self, question, contexts):
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user(question, self.memory(contexts))},
        ]

    def compressor_input(self, question, contexts, k):
        return EXTRACTION.format(
            source=self.source, header=self.header, short=self.short,
            question=question, memory=self.memory(contexts), k=k,
        )

    def parse(self, text):
        return answer_span(text).split("\n")[0].strip()

    def score(self, text, gold):
        pred = self.parse(text)
        return {"em": float(normalize(pred) == normalize(gold)), "f1": token_f1(pred, gold)}


class HotpotQA(Task):
    pass


class LoCoMo(Task):
    short = "dialogue turns"

    def format_doc(self, index, doc):
        return f"[{index}] Date: {doc['date']} | Turn: {doc['turn']}\nDialogue: {doc['text']}"

    def score(self, text, gold):
        return super().score(text, gold) | {"b1": bleu1(self.parse(text), gold)}


class PersonaMem(Task):
    system = (
        "You are a helpful assistant with a long-term memory. "
        "Answer questions based on the provided conversation history."
    )
    source, header, short = "conversation history", "Conversation History", "conversation"
    metric = "accuracy"
    answer_format = "the letter of the most appropriate model response in the form \"Answer: (<letter>)\""

    def format_doc(self, index, doc):
        return f"[{index}] Turn {doc['turn']} ({doc['role']}): {doc['text']}"

    def user(self, question, memory):
        return f"{memory}\n\n{question}\n\n{self.instruction()}"

    def parse(self, text):
        text = answer_span(text).lower()
        match = re.search(r"\(([a-d])\)", text) or re.search(r"\b([a-d])\b", text)
        return f"({match.group(1)})" if match else ""

    def score(self, text, gold):
        return {"accuracy": float(self.parse(text) == gold.strip().lower())}


TASKS = {"hotpotqa": HotpotQA(), "locomo": LoCoMo(), "personamem": PersonaMem()}

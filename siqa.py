import re
from typing import Optional

import verifiers as vf
from datasets import Dataset, load_dataset
from verifiers.parsers.parser import Parser
from verifiers.types import Messages

LETTERS = ("A", "B", "C")

class SIQAParser(Parser):
    """Parser for SIQA multiple choice answers."""
    
    _BOXED = re.compile(r"\\boxed\{([ABC])\}", re.IGNORECASE)
    _LABELED = re.compile(r"(?:ANSWER|CHOICE|SELECT|PICK)\s*(?:IS|[:=])?\s*\(?([ABC])\b", re.IGNORECASE)
    _STANDALONE = re.compile(r"^[ABC]\s*$", re.IGNORECASE)
    
    def parse(self, text: str) -> Optional[str]:
        if not text:
            return None
        text = text.strip().upper()
        
        if text in LETTERS:
            return text
        
        if m := self._BOXED.search(text):
            return m.group(1)
        
        if m := self._LABELED.search(text):
            return m.group(1)
        
        if self._STANDALONE.match(text):
            return text[0]
        
        # Try to find any A, B, C as answer
        for letter in LETTERS:
            if letter in text:
                return letter
        return None
    
    def parse_answer(self, completion: Messages) -> Optional[str]:
        content = completion[-1]["content"] if isinstance(completion, list) else completion
        return self.parse(content)


def load_environment(split: str = "validation", **kwargs) -> vf.Environment:
    """Load Social IQA environment for social intelligence reasoning.
    
    Args:
        split: Dataset split - "train", "validation", or "test"
    """
    valid_splits = ["train", "validation", "test"]
    if split not in valid_splits:
        raise ValueError(f"Invalid split '{split}'. Must be one of {valid_splits}")
    
    def generator():
        raw = load_dataset("allenai/social_i_qa", split=split)
        
        for ex in raw:
            question = ex["question"]
            context = ex["context"]
            answer_a = ex["answerA"]
            answer_b = ex["answerB"]
            answer_c = ex["answerC"]
            correct = ex["answer"]  # 1, 2, or 3 -> A, B, C
            
            # Map numeric answer to letter
            correct_letter = LETTERS[int(correct) - 1]
            
            choices = f"A) {answer_a}\nB) {answer_b}\nC) {answer_c}"
            prompt = f"Context: {context}\n\nQuestion: {question}\n\nChoices:\n{choices}\n\nSelect the most socially intelligent answer."
            
            yield {
                "messages": [{"role": "user", "content": prompt}],
                "ground_truth": correct_letter,
                "metadata": {"source": "social_i_qa", "split": split}
            }
    
    return vf.SingleTurnEnv(
        dataset=Dataset.from_generator(generator),
        parser=SIQAParser(),
    )

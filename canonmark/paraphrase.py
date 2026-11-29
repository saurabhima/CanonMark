"""LLM paraphrase attack: ask an external model to rewrite code while keeping its behaviour.

Unlike formatting / comment stripping / renaming, a paraphrase can change the
carriers themselves (loops, operators, API choices), so CanonMark's exact
invariance does not apply. Results are cached on disk keyed by
(model, prompt version, code), because paraphrasing thousands of programs with
an 8B model is the slowest part of the evaluation.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from .canon import extract_code

PROMPT_VERSION = "v1"
INSTRUCTION = (
    "Rewrite the following Python code so that it behaves exactly the same but looks different: "
    "rename variables, restructure loops and expressions, and reorder independent statements where safe. "
    "Keep all function names and signatures unchanged. "
    "Return only the rewritten code in a single ```python code block.")


def _key(model: str, code: str) -> str:
    return hashlib.sha256(f"{model}\0{PROMPT_VERSION}\0{code}".encode()).hexdigest()


class Paraphraser:
    def __init__(self, model: str, cache_path: str | Path, batch_size: int = 8, max_new_tokens: int = 768,
                 dtype: str = "auto"):
        self.model_name = model
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.dtype = dtype
        self.cache_path = Path(cache_path)
        self.cache: dict[str, str | None] = {}
        if self.cache_path.is_file():
            for line in open(self.cache_path):
                r = json.loads(line)
                self.cache[r["key"]] = r["code"]
        self._model = self._tok = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        td = {"auto": torch.bfloat16 if device == "cuda" else torch.float32,
              "bfloat16": torch.bfloat16, "float32": torch.float32}[self.dtype]
        try:
            tok = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=td).to(device).eval()
        except OSError as e:
            raise SystemExit(
                f"Could not load paraphraser {self.model_name!r}: {e}\n"
                "Llama models are gated on Hugging Face: accept the licence on the model page and log in "
                "(huggingface-cli login), or use an ungated model, e.g. --paraphraser Qwen/Qwen2.5-7B-Instruct.")
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self._model, self._tok = model, tok

    def _generate(self, codes: list[str]) -> list[str | None]:
        import torch
        self._load()
        tok, model = self._tok, self._model
        texts = [tok.apply_chat_template([{"role": "user", "content": f"{INSTRUCTION}\n\n```python\n{c}\n```"}],
                                         tokenize=False, add_generation_prompt=True) for c in codes]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        res = []
        for row in out[:, enc["input_ids"].shape[1]:]:
            code = extract_code(tok.decode(row, skip_special_tokens=True))
            try:
                ast.parse(code)
                res.append(code if code.strip() else None)
            except (SyntaxError, ValueError):
                res.append(None)                      # unusable paraphrase
        return res

    def paraphrase_many(self, codes: list[str], log=print) -> list[str | None]:
        """Paraphrase each code (cached). None means the paraphraser produced no valid Python."""
        todo = sorted({c for c in codes if c.strip() and _key(self.model_name, c) not in self.cache})
        if todo:
            log(f"paraphrasing {len(todo)} new programs with {self.model_name} "
                f"({len(set(codes)) - len(todo)} cached)")
        with open(self.cache_path, "a") as f:
            for i in range(0, len(todo), self.batch_size):
                batch = todo[i:i + self.batch_size]
                for c, p in zip(batch, self._generate(batch)):
                    k = _key(self.model_name, c)
                    self.cache[k] = p
                    f.write(json.dumps({"key": k, "code": p}) + "\n")
                f.flush()
                log(f"  {min(i + self.batch_size, len(todo))}/{len(todo)}")
        return [self.cache.get(_key(self.model_name, c)) if c.strip() else None for c in codes]

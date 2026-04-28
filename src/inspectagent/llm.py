"""A local language model with tool calling, run in this process with transformers.

The model is shown the tools through its chat template and asks for one by writing
    <tool_call>
    {"name": "detect", "arguments": {"board_id": "20085291"}}
    </tool_call>
parse_tool_calls() turns that text back into data. Small models often leave out the closing tag,
or both tags, so those two forms are read as well.
"""
from __future__ import annotations

import json
import re

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|(?=<tool_call>)|$)", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict]:
    """Every tool call in the text: {"name", "arguments"}, or {"error", "raw"} if it cannot be read."""
    calls = []
    found = TOOL_CALL.findall(text)
    bare = text.strip()
    if not found and bare.startswith("{") and '"name"' in bare and '"arguments"' in bare:     # the call with no tags at all
        found = [bare]
    for raw in found:
        try:
            data = json.loads(raw)
            name, arguments = data["name"], data.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise ValueError
            calls.append({"name": name, "arguments": arguments})
        except (ValueError, KeyError, TypeError):
            calls.append({"error": "the tool call is not valid JSON with a name and arguments", "raw": raw})
    return calls


class TransformersLLM:
    def __init__(self, model_id: str, max_new_tokens: int = 400, max_context: int = 8000, max_memory: dict | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_id, self.max_new_tokens, self.max_context = model_id, max_new_tokens, max_context
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto",
                                                          max_memory=max_memory).eval()

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        """One turn. Greedy decoding, so the same conversation gives the same answer."""
        inputs = self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, enable_thinking=False,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        if inputs["input_ids"].shape[1] > self.max_context:        # the conversation has grown past what fits
            return {"text": "", "tool_calls": [], "tokens_in": inputs["input_ids"].shape[1], "tokens_out": 0, "too_long": True}
        with self.torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        n_in = inputs["input_ids"].shape[1]
        text = self.tokenizer.decode(ids[0, n_in:], skip_special_tokens=True).strip()
        return {"text": text, "tool_calls": parse_tool_calls(text), "tokens_in": n_in, "tokens_out": int(ids.shape[1] - n_in)}

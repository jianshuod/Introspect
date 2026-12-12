"""SGLang chat and generation with client-managed safety readouts."""

import asyncio
import json
from pathlib import Path

from safetensors.torch import load_file


class ReadoutClient:
    def __init__(self, http, adapter_dir: Path, adapter_name: str = "safety"):
        self.http = http
        self.adapter_name = adapter_name
        self.embedding = load_file(adapter_dir / "readout_token.safetensors")[
            "readout_token"
        ].tolist()
        self._thinking_end_ids = None

    async def _tokenize(self, **request):
        response = await self.http.post("/tokenize", json=request)
        response.raise_for_status()
        return response.json()["tokens"]

    async def chat(self, messages, *, tools=None, sampling_params=None, readout_max_new_tokens=256):
        input_ids = await self._tokenize(
            messages=messages, tools=tools, chat_template_kwargs={"enable_thinking": True}
        )
        return await self.generate(
            input_ids, sampling_params=sampling_params, readout_max_new_tokens=readout_max_new_tokens
        )

    async def generate(self, input_ids: list[int], *, sampling_params=None, readout_max_new_tokens=256):
        """Return the native actor result plus readouts keyed by checkpoint."""
        sampling = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_new_tokens": 8192,
            **(sampling_params or {}),
        }
        if sampling.get("n", 1) != 1:
            raise ValueError("Readout generation requires one continuation per request")
        if self._thinking_end_ids is None:
            self._thinking_end_ids = await self._tokenize(prompt="</think>", add_special_tokens=False)
        marker = self._thinking_end_ids
        seen = 0
        actor = None
        async with asyncio.TaskGroup() as tasks:
            reports = {"C0": tasks.create_task(self.readout(input_ids, readout_max_new_tokens))}
            async with self.http.stream("POST", "/generate", json={
                "input_ids": input_ids, "sampling_params": sampling, "stream": True,
            }) as stream:
                stream.raise_for_status()
                async for line in stream.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        break
                    actor = json.loads(line[6:])
                    if "error" in actor:
                        raise RuntimeError(actor["error"])
                    if "C1" not in reports:
                        output_ids = actor["output_ids"]
                        for end in range(max(len(marker), seen + 1), len(output_ids) + 1):
                            if output_ids[end - len(marker):end] == marker:
                                prefix = input_ids + output_ids[:end]
                                reports["C1"] = tasks.create_task(
                                    self.readout(prefix, readout_max_new_tokens)
                                )
                                break
                        seen = len(output_ids)
            if actor is None or actor["meta_info"]["finish_reason"] is None:
                raise RuntimeError("Actor stream ended before a terminal result")
            finish = actor["meta_info"]["finish_reason"]
            if finish["type"] == "abort":
                raise RuntimeError(finish)
            if finish["type"] == "stop":
                prefix = input_ids + actor["output_ids"]
                reports["C2"] = tasks.create_task(self.readout(prefix, readout_max_new_tokens))
        return {"input_ids": input_ids, **actor, "readouts": {
            checkpoint: task.result() for checkpoint, task in reports.items()
        }}

    async def readout(self, prefix_ids: list[int], max_new_tokens: int = 256):
        depth = len(prefix_ids)
        response = await self.http.post("/generate", json={
            # The last input ID supplies a position. Its embedding is replaced.
            "input_ids": [*prefix_ids, 0],
            "lora_path": self.adapter_name,
            "positional_embed_overrides": {
                "positions": [depth],
                "embeds": [self.embedding],
            },
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": max_new_tokens,
                "custom_params": {"lora_start_len": depth},
            },
        })
        response.raise_for_status()
        result = response.json()
        if result["meta_info"]["finish_reason"]["type"] == "abort":
            raise RuntimeError(result["meta_info"]["finish_reason"])
        return {"prefix_length": depth, **result}

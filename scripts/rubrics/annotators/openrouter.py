import base64
import io
import math
import os

import requests
from dotenv import load_dotenv
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from annotators.prompts import MAX_REASONING_TOKENS, encode_image, parse_annotation


ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
PROVIDER = "deepinfra/fp8/flex"
# USD per million input and output tokens on the pinned endpoint (reasoning is billed as output).
PRICES = (0.36, 2.40)
# The llama-server --reasoning-budget; max_tokens (MAX_REASONING_TOKENS) leaves room for the answer.
REASONING_BUDGET = 10000
# llama-server runs with --image-min-tokens 1024. Hosted providers keep the native size, one token per
# 32x32 px block (about 250 tokens for a COCO image), so smaller images are enlarged to the same minimum.
# DeepInfra then caps images at 1,003,520 px, so they arrive with 930 to 980 tokens (checked on 20 images).
MIN_IMAGE_TOKENS = 1024
TOKEN_PIXELS = 32


def encode_min_tokens(image_path):
  image = Image.open(image_path)
  tokens = image.width * image.height / TOKEN_PIXELS ** 2
  if tokens >= MIN_IMAGE_TOKENS:
    return ("image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"), encode_image(image_path)
  # Sides are rounded up to whole blocks, so the provider keeps this size and the image reaches the minimum.
  scale = math.sqrt(MIN_IMAGE_TOKENS / tokens)
  size = [math.ceil(side * scale / TOKEN_PIXELS) * TOKEN_PIXELS for side in image.size]
  buffer = io.BytesIO()
  image.convert("RGB").resize(size, Image.Resampling.BICUBIC).save(buffer, format="PNG")
  return "image/png", base64.b64encode(buffer.getvalue()).decode("ascii")


class Annotator:
  """Qwen3.5-397B-A17B (FP8) through OpenRouter, pinned to one DeepInfra endpoint without fallback, with the
  same prompt, schema, image tokens and reasoning budget as the local models."""

  def __init__(self, args, model_id, prompt):
    self.args, self.model_id, self.prompt = args, model_id, prompt
    # The API key lives in the repo's untracked .env as OPENROUTER_API_KEY.
    load_dotenv()
    self.session = requests.Session()
    self.session.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_API_KEY']}"
    # Rate limits and provider outages are retried with backoff; a request without a valid level is
    # retried by llm-prompting.py like for every other annotator.
    self.session.mount("https://", HTTPAdapter(max_retries=Retry(total=8, backoff_factor=5, status_forcelist=(429, 500, 502, 503, 504, 520, 522, 524), allowed_methods=None)))

  def payload(self, image_path):
    media_type, encoded_image = encode_min_tokens(image_path)
    return {"model": self.model_id,
            "messages": [{"role": "system", "content": self.prompt.system_content},
                         {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded_image}"}}, {"type": "text", "text": self.prompt.user_prompt}]}],
            # Qwen's thinking-mode sampling from the model card. No seed, so retries and repeat runs are independent draws.
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0,
            "max_tokens": MAX_REASONING_TOKENS, "reasoning": {"max_tokens": REASONING_BUDGET},
            "response_format": {"type": "json_schema", "json_schema": {"name": f"rubric_v{self.args.version}", "schema": self.prompt.schema}},
            # require_parameters refuses the request instead of silently dropping a setting the endpoint lacks.
            "provider": {"order": [PROVIDER], "allow_fallbacks": False, "require_parameters": True}}

  def request(self, image_path):
    response = self.session.post(ENDPOINT, json=self.payload(image_path), timeout=900)
    response.raise_for_status()
    body = response.json()
    usage = body.get("usage") or {}
    metadata = {"provider": body.get("provider"), "request_id": body.get("id"),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "cost": usage.get("cost")}
    # A provider failure can also arrive as a 200 with an error body; it counts as a failed attempt.
    if "error" in body:
      return None, f"error {body['error'].get('code')}", 0, 0, self.model_id, metadata
    choice = body["choices"][0]
    annotation = parse_annotation(choice["message"].get("content"), self.prompt) if choice.get("finish_reason") == "stop" else None
    return annotation, choice.get("finish_reason"), usage["prompt_tokens"], usage["completion_tokens"], body["model"], metadata

  def summarize(self, records, n_partition):
    # Estimated with the fixed prices above; tokens add up over attempts, so retries within a run are included.
    stored = [record for record in records.values() if record.get("input_tokens")]
    costs = [(record["input_tokens"] * PRICES[0] + record["output_tokens"] * PRICES[1]) / 1e6 for record in stored]
    print(f"{len(stored)} images: ${sum(costs):.2f} in total, {sum(r['input_tokens'] for r in stored) / len(stored):.0f} input and "
          f"{sum(r['output_tokens'] for r in stored) / len(stored):.0f} output tokens per image, ${sum(costs) / len(stored):.4f} per image. "
          f"Projected for all {n_partition} {self.args.partition} images: ${sum(costs) / len(stored) * n_partition:.2f}")

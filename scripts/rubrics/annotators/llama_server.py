import os

import requests

from annotators.prompts import MAX_REASONING_TOKENS, encode_image, parse_annotation


ENDPOINT = os.environ.get("MODEL_ENDPOINT", "http://127.0.0.1:8080/v1/chat/completions")


class Annotator:
  """Local models served by llama-server, which serves a single model and ignores the id."""

  def __init__(self, args, model_id, prompt):
    self.args, self.model_id, self.prompt = args, model_id, prompt

  def payload(self, image_path):
    encoded_image = encode_image(image_path)
    payload = {"model": self.model_id, "messages": [{"role": "system","content": self.prompt.system_content,},{"role": "user","content": [{"type": "image_url","image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"}},{"type": "text","text": self.prompt.user_prompt,},]},],"temperature": self.args.temperature or 0.0,"top_p": 0.95,"max_tokens": MAX_REASONING_TOKENS,"chat_template_kwargs": {"enable_thinking": True}}
    if self.args.response_format == "json":
      payload["response_format"] = {"type": "json_schema", "json_schema": {"name": f"rubric_v{self.args.version}", "schema": self.prompt.schema}}
    return payload

  def request(self, image_path):
    response = requests.post(ENDPOINT, headers={"Content-Type": "application/json"}, json=self.payload(image_path), timeout=900)
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    usage = body.get("usage") or {}
    return (parse_annotation(choice["message"].get("content"), self.prompt), choice.get("finish_reason"), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), body.get("model", self.model_id))

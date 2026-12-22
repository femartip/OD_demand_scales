import sys
import time

import anthropic
import pandas as pd
from dotenv import load_dotenv

from annotators.prompts import MAX_REASONING_TOKENS, encode_image, inline_refs, parse_annotation, strip_keys


# USD per million input and output tokens (reasoning is billed as output); the Batch API halves both.
PRICES = {"claude-sonnet-5-5": (2.0, 10.0)}


class Annotator:
  """Claude through the Anthropic API, with the same prompt and schema as the local models."""

  def __init__(self, args, model_id, prompt):
    self.args, self.model_id, self.prompt = args, model_id, prompt
    self.batched = not args.no_batch
    # Structured outputs reject numeric bounds and $defs under anyOf, so references are inlined and
    # bounds dropped; the validator still checks every answer against the original schema.
    self.schema = strip_keys(inline_refs(prompt.schema, prompt.schema.get("$defs", {})), {"$schema", "$defs", "minimum", "maximum"})
    # The API key lives in the repo's untracked .env; variables already set in the shell take precedence.
    load_dotenv()
    self.client = anthropic.Anthropic()

  def params(self, image_path):
    media_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    return {"model": self.model_id, "max_tokens": MAX_REASONING_TOKENS, "system": self.prompt.system_content, "thinking": {"type": "adaptive"},
            "output_config": {"effort": "xhigh", "format": {"type": "json_schema", "schema": self.schema}},
            "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": media_type, "data": encode_image(image_path)}},
                                                      {"type": "text", "text": self.prompt.user_prompt}]}]}

  def read_message(self, message):
    text = next((block.text for block in message.content if block.type == "text"), None)
    return parse_annotation(text, self.prompt), message.stop_reason, message.usage.input_tokens, message.usage.output_tokens, message.model

  def request(self, image_path):
    return self.read_message(self.client.messages.create(**self.params(image_path)))

  def run(self, pending, write, batch_path):
    # Submitted batch ids are saved before waiting, so an interrupted run collects the batches
    # it already paid for instead of submitting them again.
    if not batch_path.is_file():
      if not pending:
        sys.exit(0)
      price_in, price_out = PRICES[self.args.model]
      input_tokens = self.client.messages.count_tokens(**{key: self.params(pending[0][1])[key] for key in ("model", "system", "messages")}).input_tokens
      worst_case = len(pending) * (input_tokens * price_in + MAX_REASONING_TOKENS * price_out) / 1e6 * 0.5
      print(f"{len(pending)} images, ~{input_tokens} input tokens each: at most ${worst_case:.2f} if every call used all {MAX_REASONING_TOKENS} output tokens")
      if not self.args.confirm:
        print("Nothing submitted; rerun with --confirm to submit")
        sys.exit(0)
      for start in range(0, len(pending), self.args.batch_size):
        chunk = pending[start:start + self.args.batch_size]
        batch = self.client.messages.batches.create(requests=[{"custom_id": image_id, "params": self.params(image_path)} for image_id, image_path in chunk])
        with open(batch_path, "a") as batch_file:
          batch_file.write(batch.id + "\n")
        print(f"Submitted batch {batch.id} with {len(chunk)} images")
    for batch_id in batch_path.read_text().split():
      while (batch := self.client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        print(f"{batch_id}: {batch.request_counts.processing} still processing", flush=True)
        time.sleep(60)
      for result in self.client.messages.batches.results(batch_id):
        record = {"annotation": None, "stop_reason": result.result.type, "model": self.model_id, "seconds": None, "input_tokens": 0, "output_tokens": 0, "batch": True}
        if result.result.type == "succeeded":
          annotation, stop_reason, input_tokens, output_tokens, model = self.read_message(result.result.message)
          record.update(annotation=annotation, stop_reason=stop_reason, model=model, input_tokens=input_tokens, output_tokens=output_tokens)
        write(result.custom_id, record)
    batch_path.unlink()

  def summarize(self, records, n_partition):
    # Estimated from the stored records with the fixed prices above; the Anthropic Console has the billed amount.
    # A retried batch image keeps only its last record, so earlier failed attempts are not counted here.
    price_in, price_out = PRICES[self.args.model]
    stored = pd.DataFrame([record for record in records.values() if record.get("input_tokens")])
    standard = (stored["input_tokens"] * price_in + stored["output_tokens"] * price_out) / 1e6
    total = (standard * stored["batch"].map({True: 0.5, False: 1.0})).sum()
    print(f"{len(stored)} images: ${total:.2f} in total, "
          f"{stored['input_tokens'].mean():.0f} input and {stored['output_tokens'].mean():.0f} output tokens per image")
    print(f"Per image: ${standard.mean() / 2:.4f} with batches, ${standard.mean():.4f} standard. "
          f"Projected for all {n_partition} {self.args.partition} images: ${standard.mean() / 2 * n_partition:.2f} with batches, ${standard.mean() * n_partition:.2f} standard")

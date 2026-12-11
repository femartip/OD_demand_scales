import os

from dotenv import load_dotenv
from openai import OpenAI

from annotators.prompts import encode_image, load_decision_questions


# USD per million uncached input tokens; output tokens are not charged.
PRICE_INPUT = 0.10


class Annotator:
  """OpenAI Decisions API: the same seven-option choice questions as the local decision model, answered in
  one request per image, with a probability for every option and no generated text."""

  def __init__(self, args, model_id, config):
    self.args, self.model_id = args, model_id
    self.state, questions = load_decision_questions(config, args.dataset)
    self.questions = [{"type": "choice", "name": name, "instructions": question["instructions"],
                       "choices": [{"value": value, "description": description} for value, description in question["criteria"].items()]}
                      for name, question in questions.items()]
    # The API key lives in the repo's untracked .env as OPENAI_KEY.
    load_dotenv()
    self.client = OpenAI(api_key=os.environ["OPENAI_KEY"])

  def request(self, image_path):
    media_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    # The image is sent at its original resolution, as the local decision model reads it.
    decision = self.client.decisions.create(model=self.model_id, questions=self.questions, input=[{"role": "user", "content": [
      {"type": "input_text", "text": self.state},
      {"type": "input_image", "image_url": f"data:{media_type};base64,{encode_image(image_path)}", "detail": "original"}]}])
    # A refused question leaves its dimension without a level, kept as its choice like no target and unassessable.
    annotation = {}
    for answer in decision.answers:
      if answer.type == "refusal":
        annotation[answer.name] = {"level": None, "choice": "refusal", "confidence": None, "probabilities": None}
      else:
        annotation[answer.name] = {"level": int(answer.choice[-1]) if answer.choice.startswith("level_") else None, "choice": answer.choice,
                                   "confidence": answer.confidence, "probabilities": {option.value: option.probability for option in answer.probabilities}}
    annotation["target_count_estimate"] = 0 if annotation["target_abundance"]["choice"] == "no_target" else None
    return annotation, None, decision.usage.input_tokens, decision.usage.output_tokens, decision.model

  def summarize(self, records, n_partition):
    tokens = sum(record["input_tokens"] for record in records.values()) / len(records)
    print(f"{len(records)} images: {tokens:.0f} input tokens per image, ${tokens * PRICE_INPUT / 1e6:.5f} per image (cached input counted at the full price). "
          f"Projected for all {n_partition} {self.args.partition} images: ${tokens * PRICE_INPUT / 1e6 * n_partition:.2f}")

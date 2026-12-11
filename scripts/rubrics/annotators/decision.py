import torch
from PIL import Image
from transformers import AutoModel

from annotators.prompts import load_decision_questions


REVISIONS = {"LiquidAI/d1-2B": "8d1a2371d74692795ed438fef5c425f2978c80f0"}


class Annotator:
  """Decision ("System One") models: one forward pass answers a typed choice question per dimension, with a
  probability for every option and no generated text. Only the answer format differs from the LLM prompt."""

  def __init__(self, args, model_id, config):
    self.model_id = model_id
    self.state, self.questions = load_decision_questions(config, args.dataset)
    # The weights and the remote code are pinned to one commit, so every run uses the same model.
    self.model = AutoModel.from_pretrained(model_id, revision=REVISIONS[model_id], trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()

  def request(self, image_path):
    result = self.model.system_one(self.state, self.questions, media=[Image.open(image_path).convert("RGB")])
    torch.cuda.synchronize()
    # The merger and analyses read each dimension's level; no target and unassessable leave it empty and are
    # kept as the dimension's choice. Image-level status follows target abundance, as for the LLMs.
    annotation = {}
    for dimension, answer in result["answers"].items():
      choice = answer["choice"]
      annotation[dimension] = {"level": int(choice[-1]) if choice.startswith("level_") else None, "choice": choice, "confidence": answer["confidence"], "probabilities": answer["probabilities"]}
    annotation["target_count_estimate"] = 0 if annotation["target_abundance"]["choice"] == "no_target" else None
    return annotation, None, result["usage"]["input_tokens"], 0, self.model_id

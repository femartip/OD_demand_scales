import base64
import os
import json
import re
from types import SimpleNamespace

from jsonschema import Draft202012Validator

from common.experiment import resolve_repo_path


TASK = "object detection"
TASK_DEFINITION = "Object detection consists of determining the position of the objects in a given image, i.e. generating a rectangular bounding box that tightly frames each detected object and then establishing which of the available categories each one belongs to"

# Reasoning stays enabled for every assessment. On some borderline images the
# model enters an unbounded self-verification loop, exhausts the context window
# and returns no level at all (19 of the first 667 v16 calibration rows, 2.8%).
# The loop is bounded server-side with --reasoning-budget, which closes the
# thinking block and lets the model state its level; see the llama-server command
# in README.md. This client-side cap only bounds the cost of one request, so a
# runaway ends in ~3 minutes instead of consuming the whole window.
# Must exceed the server --reasoning-budget so the level still fits after the
# thinking block is closed; otherwise the answer itself gets truncated.
MAX_REASONING_TOKENS = int(os.environ.get("MAX_REASONING_TOKENS", 12000))
VALID_LEVELS = {"1", "2", "3", "4", "5"}


def encode_image(image_path):
  return base64.b64encode(open(image_path, 'rb').read()).decode('ascii')


def build_prompt_content(prompt_text, image_dir):
  content = []
  for section in re.split(r"(\[IMAGE:[^\]]+\])", prompt_text):
    image_match = re.fullmatch(r"\[IMAGE:([^\]]+)\]", section)
    if image_match:
      encoded_image = encode_image(image_dir / image_match.group(1))
      content.append({"type": "image_url","image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},})
    elif section:
      content.append({"type": "text", "text": section})
  return content


def inline_refs(node, defs):
  if isinstance(node, dict):
    if "$ref" in node:
      return inline_refs(defs[node["$ref"].split("/")[-1]], defs)
    return {key: inline_refs(value, defs) for key, value in node.items()}
  if isinstance(node, list):
    return [inline_refs(value, defs) for value in node]
  return node


def strip_keys(node, keys):
  if isinstance(node, dict):
    return {key: strip_keys(value, keys) for key, value in node.items() if key not in keys}
  if isinstance(node, list):
    return [strip_keys(value, keys) for value in node]
  return node


def fill_markers(text, config, dataset):
  text = text.replace("[TASK_DEFINITION]", TASK_DEFINITION).replace("[TASK]", TASK)
  if "[TARGET CATEGORIES]" in text:
    categories = json.loads(resolve_repo_path(config["rubric"]["target_categories"][dataset]).read_text(encoding="utf-8"))
    text = text.replace("[TARGET CATEGORIES]", ", ".join(categories))
  return text


def load_llm_prompt(args, config):
  """The generative annotators' prompt: system content, user prompt and, for JSON output, the schema."""
  prompt_key = f"prompt_{args.prompt_strategy}"
  if args.response_format == "json":
    prompt_key = "prompt_joint" if args.prompt_strategy == "zeroshot" else "prompt_fewshot_json"
  if args.dimension:
    separate_prompts = config["rubric"]["prompts_separate"]
    if args.dimension not in separate_prompts:
      raise ValueError(f"Unknown dimension: {args.dimension}; choose from {', '.join(separate_prompts)}")
    prompt_path = resolve_repo_path(separate_prompts[args.dimension])
  else:
    if prompt_key not in config["rubric"]:
      raise ValueError(f"Experiment v{args.version} does not define rubric.{prompt_key}")
    prompt_path = resolve_repo_path(config["rubric"][prompt_key])
  prompt_template = prompt_path.read_text(encoding="utf-8")
  if prompt_template.count("[TARGET_IMAGE]") != 1:
    raise ValueError(f"{prompt_path} must contain exactly one [TARGET_IMAGE] marker")
  for marker in ("[TASK]", "[TASK_DEFINITION]"):
    if marker not in prompt_template:
      raise ValueError(f"{prompt_path} must contain the {marker} marker")
  system_prompt, user_prompt = fill_markers(prompt_template, config, args.dataset).split("[TARGET_IMAGE]", maxsplit=1)

  image_markers = re.findall(r"\[IMAGE:[^\]]+\]", system_prompt)
  if args.prompt_strategy == "zeroshot" and image_markers:
    raise ValueError(f"Zero-shot prompt {prompt_path} must not contain example images")
  if args.prompt_strategy == "fewshot" and not image_markers:
    raise ValueError(f"Few-shot prompt {prompt_path} must contain at least one example image")
  example_dir = resolve_repo_path(config["rubric"].get("examples", prompt_path.parent))

  prompt = SimpleNamespace(path=prompt_path, system_content=build_prompt_content(system_prompt, example_dir), user_prompt=user_prompt,
                           response_format=args.response_format, schema=None, validator=None)
  if args.response_format == "json":
    schema = json.loads(resolve_repo_path(config["rubric"]["response_schema"]).read_text(encoding="utf-8"))
    if args.dimension:
      fields = {args.dimension, "target_count_estimate", "target_inventory_uncertain", "depiction_types"}
      for branch in schema["anyOf"]:
        branch["properties"] = {key: value for key, value in branch["properties"].items() if key in fields}
        branch["required"] = list(branch["properties"])
    Draft202012Validator.check_schema(schema)
    prompt.schema, prompt.validator = schema, Draft202012Validator(schema)
  return prompt


def parse_level(text):
  """Accept only an unambiguous level, so a cut-off reasoning trace can never be stored as one."""
  text = (text or "").strip()
  if text in VALID_LEVELS:
    return text
  match = re.fullmatch(r"[^\d]*([1-5])[^\d]*", text)
  return match.group(1) if match else None


def reject_json_constant(value):
  raise ValueError(f"Invalid JSON constant: {value}")


def parse_annotation(text, prompt):
  if prompt.response_format == "level":
    return parse_level(text)
  try:
    annotation = json.loads(text or "", parse_constant=reject_json_constant)
  except ValueError:
    return None
  return annotation if prompt.validator.is_valid(annotation) else None


def load_decision_questions(config, dataset):
  """The decision annotators' questions, built from the separate dimension prompts: the shared preamble
  (task, eligible categories, image-wide rules) without its output instructions is the state, each
  dimension section the question, and its anchors the options, plus no target and unassessable."""
  state, questions = None, {}
  for dimension, path in config["rubric"]["prompts_separate"].items():
    text = resolve_repo_path(path).read_text(encoding="utf-8")
    heading = dimension.replace("_", " ").upper()
    preamble, section = text.split(f"\n{heading}\n", maxsplit=1)
    state = fill_markers(preamble.split("For the requested dimension, provide:")[0], config, dataset).strip()
    section = section.split("\nOUTPUT\n")[0]
    criteria = {f"level_{level}": anchor for level, anchor in re.findall(r"^Level ([1-5]): (.+)$", section, flags=re.M)}
    criteria["no_target"] = "No eligible targets are visible."
    criteria["unassessable"] = "Eligible targets are visible, but this dimension cannot be assessed."
    instructions = re.sub(r"\n{3,}", "\n\n", re.sub(r"^Level [1-5]: .+\n", "", section, flags=re.M)).strip()
    questions[dimension] = {"type": "choice", "instructions": f"{heading}\n\n{instructions}", "criteria": criteria}
  return state, questions

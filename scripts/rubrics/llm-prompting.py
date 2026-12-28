import os
import csv
import json
import concurrent.futures
import importlib
import pandas as pd
import sys
import threading
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment import (PARTITIONS, PROMPT_STRATEGIES, annotations_dir, load_experiment_config, load_manifest, split_config_for_version,)
from annotators.prompts import load_decision_questions, load_llm_prompt


# Annotators this script can run: name -> (backend module in annotators/, model id). Each backend
# implements request(image_path) for one image; this script handles everything they share.
MODELS = {"qwen3.8-27b-q5": ("llama_server", "bartowski/Qwen3.8-27B-GGUF"),
          "qwen3.5-397b-a17b-q5": ("llama_server", "unsloth/Qwen3.5-397B-A17B-GGUF"),
          "qwen3.5-397b-a17b-openrouter": ("openrouter", "qwen/qwen3.5-397b-a17b"),
          "claude-sonnet-5-5": ("claude", "claude-sonnet-5-5"),
          "d1-2b": ("decision", "LiquidAI/d1-2B"),
          "gpt-6-luna-decisions": ("openai_decisions", "gpt-6-luna")}
# Decision models answer typed questions built from the separate dimension prompts instead of the joint prompt.
DECISION_BACKENDS = ("decision", "openai_decisions")

parser = argparse.ArgumentParser()
parser.add_argument("dataset", choices=("coco-2017", "voc-2007", "driving", "coco-rem", "coco-o", "coco-c", "bdd100k"))
#parser.add_argument("task", choices=("detection", "localization"))
parser.add_argument("version", type=int)
parser.add_argument("prompt_strategy", choices=PROMPT_STRATEGIES)
parser.add_argument("--partition", required=True, choices=PARTITIONS)
parser.add_argument("--response-format", choices=("level", "json"), default="level", help="Store a single level in CSV (default) or dimension annotations in JSONL",)
parser.add_argument("--max-samples", type=int, default=int(os.environ["MAX_SAMPLES"]) if "MAX_SAMPLES" in os.environ else None, help="Annotate only the first N manifest rows; by default annotate the whole partition",)
parser.add_argument("--image-ids", type=Path, help="Restrict the partition to a CSV with an image_id column, e.g. a fixed repeat sample")
parser.add_argument("--run-index", type=int, help="Resume a specific run (1 is the original, 2 is _run2, etc.)")
parser.add_argument("--max-label-attempts", type=int, default=int(os.environ.get("MAX_LABEL_ATTEMPTS", 5)), )
parser.add_argument("--overwrite", action="store_true", help="Replace this model's existing annotation file instead of resuming it", )
parser.add_argument("--validate-prompt", action="store_true", help="Validate the configured prompt and examples without contacting the model",)
parser.add_argument("--workers", type=int, default=1, help="Concurrent annotation requests; keep at or below the llama-server --parallel slot count, and size -c for workers x per-request context",)
parser.add_argument("--dimension", help="Use one configured separate dimension prompt (JSON zero-shot only)")
parser.add_argument("--model", choices=MODELS, default="qwen3.8-27b-q5", help="Annotator; claude-* models use the Anthropic API and decision models their typed questions, with the same rubric text")
parser.add_argument("--temperature", type=float, help="llama-server only: sampling temperature (default 0, greedy). Qwen recommends ~0.7 with thinking enabled. Runs at different temperatures are written to separate files.")
parser.add_argument("--no-batch", action="store_true", help="Claude only: send standard requests instead of Message Batches, e.g. for the pilot and the latency run")
parser.add_argument("--batch-size", type=int, default=500, help="Claude only: images per Message Batch, keeping each under the 256 MB request limit")
parser.add_argument("--confirm", action="store_true", help="Claude only: submit the batches; without it the script prints the worst-case cost and exits")
args = parser.parse_args()
backend, model_id = MODELS[args.model]
if args.dimension and (args.response_format != "json" or args.prompt_strategy != "zeroshot"):
  parser.error("--dimension requires --response-format json and zeroshot")
if backend != "llama_server" and (args.response_format != "json" or args.prompt_strategy != "zeroshot" or args.dimension or args.temperature is not None):
  parser.error(f"{args.model} requires --response-format json and zeroshot, without --dimension or --temperature")
if backend != "claude" and (args.no_batch or args.confirm):
  parser.error("--no-batch and --confirm apply to Claude models only")

dataset = args.dataset
max_samples = args.max_samples
max_label_attempts = args.max_label_attempts
task_to_evaluate = "detection"
version = args.version
experiment_config = load_experiment_config(version)
split_config = split_config_for_version(version)

image_ids = load_manifest(args.partition, dataset, split_config)
if args.run_index is not None and args.run_index < 1:
  parser.error("--run-index must be positive")
if args.image_ids:
  selected = pd.read_csv(args.image_ids, dtype=str)["image_id"]
  image_ids = image_ids[image_ids["image_id"].isin(selected)]
  if image_ids.empty or len(image_ids) != len(selected):
    parser.error("Expected unique image IDs from the selected dataset and partition")
if max_samples is not None:
  if max_samples < 1:
    parser.error("--max-samples must be positive")
  image_ids = image_ids.iloc[:max_samples]

prompt = None if backend in DECISION_BACKENDS else load_llm_prompt(args, experiment_config)
if args.validate_prompt:
  if prompt is None:
    state, questions = load_decision_questions(experiment_config, dataset)
    print(f"Valid decision questions for v{version}: " + ", ".join(f"{name} ({len(question['criteria'])} options)" for name, question in questions.items()))
  else:
    print(f"Valid {args.prompt_strategy} prompt for v{version}: {prompt.path}")
  sys.exit(0)
annotator = importlib.import_module(f"annotators.{backend}").Annotator(args, model_id, experiment_config if backend in DECISION_BACKENDS else prompt)


def read_json_annotations(path):
  records = {}
  with open(path, encoding="utf-8") as file:
    for line in file:
      record = json.loads(line)
      if record["image_id"] not in records or record["annotation"] is not None:
        records[record["image_id"]] = record
  return records


# Resume only completed annotations; failed requests remain eligible for retry.
output_annotations_dir = annotations_dir(version, args.partition)
if args.dimension:
  output_annotations_dir = output_annotations_dir / "separate" / args.dimension
os.makedirs(output_annotations_dir, exist_ok=True)
extension = "jsonl" if args.response_format == "json" else "csv"
stem = f"v{version}_{task_to_evaluate}_{args.prompt_strategy}_labelled_images_{dataset}_{args.model}"
if args.temperature:
  stem += f"_t{args.temperature:g}"
# Repeating a configuration draws a new sample rather than continuing the old one: resume a file
# that is still short of the manifest, otherwise write the next numbered run.
destination_path = output_annotations_dir / f"{stem}.{extension}"
run_index = args.run_index or 1
if run_index > 1:
  destination_path = output_annotations_dir / f"{stem}_run{run_index}.{extension}"
while args.run_index is None and destination_path.is_file() and not args.overwrite:
  if args.response_format == "json":
    done = sum(1 for record in read_json_annotations(destination_path).values() if record["annotation"] is not None)
  else:
    done = len(pd.read_csv(destination_path, delimiter=";").dropna(subset=["level"]))
  if done < len(image_ids):
    break
  run_index += 1
  destination_path = output_annotations_dir / f"{stem}_run{run_index}.{extension}"
if args.overwrite and destination_path.is_file():
  destination_path.unlink()
labelled_prev = destination_path.is_file()
already_labelled = []
if labelled_prev:
  if args.response_format == "json":
    already_labelled = [image_id for image_id, record in read_json_annotations(destination_path).items() if record["annotation"] is not None]
  else:
    already_labelled_df = pd.read_csv(destination_path, delimiter=";", dtype={'image_id': object, 'level': object})
    for i, row in already_labelled_df.iterrows():
      if pd.notna(row["level"]) and str(row["level"]).strip().lower() != "nan":
        already_labelled.append(str(row["image_id"]))


def annotate_image(image_id, image_path):
  if not image_path.is_file():
    raise FileNotFoundError(f"Manifest image not found: {image_path}")
  # Seconds and tokens add up over attempts, so they give the full latency and cost of annotating the image.
  record = {"annotation": None, "stop_reason": None, "model": model_id, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0, "batch": False}
  # Retrying the identical request is worth doing here: reasoning length varies
  # widely between calls even at temperature 0 (750 to 8,550 tokens observed for
  # one image), so a repeat attempt can terminate where the previous one did not.
  for attempt in range(max_label_attempts):
    start = time.time()
    annotation, finish_reason, input_tokens, output_tokens, model, *metadata = annotator.request(image_path)
    record.update(annotation=annotation, stop_reason=finish_reason, model=model, seconds=record["seconds"] + time.time() - start,
                  input_tokens=record["input_tokens"] + input_tokens, output_tokens=record["output_tokens"] + output_tokens)
    if metadata:
      # Keep the last request's identity and sum reported usage over attempts.
      details = metadata[0]
      record.update(provider=details["provider"], request_id=details["request_id"])
      for key in ("reasoning_tokens", "cost"):
        value = details[key]
        record[key] = (record.get(key) or 0) + value if value is not None else record.get(key)
    if annotation is not None:
      return image_id, record
    print(f"No valid annotation returned for {image_id} (finish_reason={finish_reason}). Attempt {attempt + 1}/{max_label_attempts}.")
  print(f"Could not obtain a valid annotation for {image_id}; recording it as missing.")
  return image_id, record


pending = [(str(row["image_id"]), Path(row["filepath"])) for _, row in image_ids.iterrows() if str(row["image_id"]) not in already_labelled]
print(f"{len(pending)} of {len(image_ids)} images need annotation, using {args.workers} worker(s)")

with open(destination_path, 'a', newline='', encoding='utf-8') as output_file:
    if args.response_format == "level":
      writer_CSV = csv.writer(output_file, delimiter=';')
      if not labelled_prev:
        writer_CSV.writerow(['image_id', 'level'])
        output_file.flush()

    # Rows are written in completion order rather than manifest order, and flushed
    # immediately so an interrupted run keeps every finished annotation. The dedup
    # pass below still keys on image_id, and every downstream merge joins on it.
    write_lock = threading.Lock()
    completed = 0

    def write(image_id, record):
      global completed
      with write_lock:
        if args.response_format == "json":
          output_file.write(json.dumps({"image_id": image_id, **record}, ensure_ascii=False) + "\n")
        else:
          writer_CSV.writerow([image_id, record["annotation"]])
        output_file.flush()
        completed += 1
        print(f"{completed}/{len(pending)} {image_id}: {record['annotation']}")

    if getattr(annotator, "batched", False):
      annotator.run(pending, write, destination_path.with_suffix(".batches"))
    else:
      pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
      try:
        futures = [pool.submit(annotate_image, image_id, image_path) for image_id, image_path in pending]
        for future in concurrent.futures.as_completed(futures):
          write(*future.result())
      finally:
        pool.shutdown(cancel_futures=True)


if args.response_format == "json":
  records = read_json_annotations(destination_path)
  with open(destination_path, 'w', encoding='utf-8') as output_file:
    for record in records.values():
      output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
else:
  # A retried image may already have a blank row in the CSV. Move the latest valid
  # result into its original row and remove the appended duplicate, preserving the
  # original image order used by the aggregation script.
  labelled_df = pd.read_csv(destination_path, delimiter=";", dtype={'image_id': object, 'level': object})
  valid_level = labelled_df["level"].notna() & labelled_df["level"].astype(str).str.strip().str.lower().ne("nan")
  latest_valid = labelled_df[valid_level].drop_duplicates("image_id", keep="last").set_index("image_id")["level"]

  for image_id, level in latest_valid.items():
    first_index = labelled_df.index[labelled_df["image_id"] == image_id][0]
    labelled_df.at[first_index, "level"] = level

  labelled_df = labelled_df.drop_duplicates("image_id", keep="first")
  labelled_df.to_csv(destination_path, sep=";", index=False)
print(f"Annotations finished, saved to {destination_path}")

if args.response_format == "json":
  if hasattr(annotator, "summarize"):
    annotator.summarize(records, len(load_manifest(args.partition, dataset, split_config)))
  seconds = pd.Series([record.get("seconds") for record in records.values()], dtype=float).dropna()
  if len(seconds):
    print(f"Latency per image ({len(seconds)} images): median {seconds.median():.2f} s, range {seconds.min():.2f} to {seconds.max():.2f} s")

# V22: frozen six-demand object detection rubric

## Freeze decision — 2026-12-22

V22 on `main` is the frozen rubric developed as v60 on `experimental`.
The version numbers in the development results below refer to that branch.
Use the [joint prompt](zero_shot_prompt_dimensions.txt) with the
[JSON schema](annotation_schema.json) and [COCO categories](../../categories/coco.json).
The joint prompt assigns all six ratings in one call. The individual prompts
are available for separate assessment, not for combining into a joint run.

- [Target abundance](zero_shot_prompt_target_abundance.txt)
- [Target scale](zero_shot_prompt_target_scale.txt)
- [Category diversity](zero_shot_prompt_category_diversity.txt)
- [Instance separation](zero_shot_prompt_instance_separation.txt)
- [Image degradation](zero_shot_prompt_image_degradation.txt)
- [Appearance atypicality](zero_shot_prompt_appearance_atypicality.txt)

The first five definitions and schema are unchanged from v21. Appearance
atypicality now rates the most atypical identifiable target by visible form.

Development used one local Qwen3.8-27B Q5_K_M annotator, f16 vision
projector, temperature 0, seed 16, top-p 0.95, four workers, context
65,536, minimum 1,024 image tokens, reasoning budget 10,000 and maximum
12,000 completion tokens. These are development settings, not a decision
on the final annotator. The COCO-ReM prompt fingerprint is SHA-256 of
`json.dumps([prompt.system_content, prompt.user_prompt, prompt.schema], sort_keys=True).encode()`
after loading the joint zero-shot JSON prompt:

```text
13164d9c9add99c094efec382cb0cf736c90dfb44afea2bd53a824ba0fd192b6
```

On a fresh 60-object/40-scene draw from the deduplicated abnormal-image
archive, 35/58 object-folder and 5/36 scene-folder images assessable by
both v21 and v60 reached v60 L3+. This supports the intended distinction,
not detector validity. On 94 repeat pairs assessable across v21, v60
and v61, v60 atypicality agreement was 73/94 (quadratic κ 0.883).
V61 broadened appearance cues but reduced both object-folder L3+
coverage and repeat agreement. V62 improved separation agreement
from 72% to 77% on 100 COCO controls, but reduced the L1–L2 mean
quality drop from 0.064 to 0.015 on the matched development subset.
Neither revision was adopted.

The 1,000 COCO-ReM development images yielded 954/24/8/1/0 v60
atypicality ratings at levels 1–5 and 13 images with no eligible target.
The L1–L2 decline did not replicate outside the original 100 controls.
Upper levels of separation, degradation and atypicality are sparse;
do not infer a five-level performance trend from these data.

## Original development rationale

V21 was the reference. V59 changed the lower median to a maximum.
V60 keeps that maximum, inventory, other five demands, and schema fixed.
Only the per-target appearance anchors and their explanation change.

V59 often contrasted an active pose with standing upright. The three
two-or-more-level repeat disagreements were furniture designs. Both
observations motivated this revision; these are development examples,
not independent validation.

## Checks fixed before the run

Use the same local Qwen, 100 sample images, 30 repeats, and 100 COCO
development controls as V59. No extra images, human labeling, reference
boxes, detector scores or API calls. Compare V60 directly to V59 to
isolate the anchor change, and to V21 to show the combined effect.

- Prioritize fewer repeat jumps of two or more levels without worse
  exact agreement on common assessable pairs. Report availability and
  weighted kappa separately. Thirty repeats are a screen, not proof.
- Inspect why ratings change in both directions. Check ordinary action
  versus unusual part layout and local detail versus whole-object changes.
  A reduction on the five previously noted poses alone is insufficient.
- Check the rating distribution on both COCO blocks, the object and scene
  samples, and multi-target images grouped by the original V21 inventory.
  Check other demands for incidental shifts. A control image can really
  be unusual. Neither folder membership nor level frequency is truth.
- Do not advance a candidate just because more levels are populated.
  Preserve sensitivity to identifiable unusual objects and report sparse
  levels as untested. Keep V21 if evidence is ambiguous. Detector validity
  is a different question requiring appropriately labeled images.

The original pilot and replication reports are local development artifacts
under `outputs/analysis/atypicality/v60_comparison` and
`outputs/analysis/atypicality/overnight_60_62/reports`, respectively.

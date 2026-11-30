"""Chat with LLaVA (served by Ollama) about one completed assessment run.

Run from the repo root with Ollama running and the model pulled:
    python -m pipeline.llava_context --run-id RUN_ID
    python -m pipeline.llava_context --run-id RUN_ID -q "What changed at building 9?"
    python -m pipeline.llava_context --run-id RUN_ID --dry-run

Without -q, questions are read interactively until an empty line. With
--dry-run, the images and prompts are written without calling the model.

A general question gets the marked-up after image. A question naming a
building gets that building's before and after crops side by side. Grades,
review status, and available anomaly scores are supplied as prompt text.
"""

import argparse
import base64
import json
import math
import re
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import config
from .runs import validate_run_id
from .stage2_inputs import ROOT, load_source_images, read_stage2_export
from .stage3 import crop_bounds
from .stage4 import DISPLAY_LABELS, LABELS


OUTLINE = "#ffe600"
PANEL_SIZE = 320
PANEL_GAP = 16
BUILDING_PATTERN = re.compile(r"\b(?:building|id|box)\s*#?\s*(\d+)\b", re.IGNORECASE)
ASSESSMENT_NOTE = (
    "Use the recorded Stage 4 grade and review status when asked about severity. Describe visible changes "
    "separately from the recorded assessment. The grade describes visible damage in this imagery. "
    "The optional anomaly score measures how unusual the after crop looks relative to the normal references used for this run. "
    "Lighting, shadows, and misalignment can affect it. Keep an unavailable grade or anomaly score unavailable. "
    "Do not convert scores to damage percentages, infer causes, or revise the recorded grade. "
    "Say when the image is too unclear for a visual observation."
)


def index_report(path, records_key, stage2):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["run_id"] != stage2["run_id"] or report["pair_id"] != stage2["pair_id"]:
        raise ValueError(f"Report belongs to a different run or image pair: {path}")
    source_hashes = {key: stage2[key]["source_sha256"] for key in ("before", "after")}
    if report["source_sha256"] != source_hashes:
        raise ValueError(f"Report source image hashes differ from Stage 2: {path}")
    records = report[records_key]
    index = {record["box_id"]: record for record in records}
    expected_ids = {box["box_id"] for box in stage2["after"]["boxes"]}
    if any(type(key) is not int for key in index) or len(index) != len(records) or set(index) != expected_ids:
        raise ValueError(f"Report building IDs differ from Stage 2: {path}")
    return index


def load_run(run_id):
    validate_run_id(run_id)
    boxes_path = ROOT / config.STAGE2_OUTPUT_DIR / run_id / "boxes.json"
    grades_path = ROOT / config.STAGE4_OUTPUT_DIR / run_id / "damage_grades.json"
    anomalies_path = ROOT / config.STAGE3_OUTPUT_DIR / run_id / "anomalies.json"
    stage2 = read_stage2_export(boxes_path)
    if stage2["run_id"] != run_id:
        raise ValueError(f"Stage 2 export does not match the requested run: {boxes_path}")
    if not grades_path.exists() and not anomalies_path.exists():
        raise FileNotFoundError("No assessment reports for run " + run_id)
    grades = index_report(grades_path, "buildings", stage2) if grades_path.exists() else {}
    anomalies = index_report(anomalies_path, "boxes", stage2) if anomalies_path.exists() else {}
    (_, before), (_, after) = load_source_images(stage2)

    buildings = []
    for box in stage2["after"]["boxes"]:
        box_id = box["box_id"]
        grade = review = None
        if grades:
            assessment = grades[box_id]
            grade = assessment["damage_grade"]
            status = assessment["status"]
            review = assessment["review_required"]
            if grade is None:
                valid_grade = status == "unable_to_assess"
            else:
                valid_grade = (status == "provisional" and type(grade) is int and 0 <= grade < len(LABELS)
                               and assessment["damage_label"] == LABELS[grade])
            if not valid_grade or type(review) is not bool:
                raise ValueError(f"Invalid Stage 4 assessment for building {box_id}: {grades_path}")
        anomaly = anomalies.get(box_id, {})
        score = anomaly["anomaly_score"] if anomaly.get("status") == "completed" else None
        if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
            raise ValueError(f"Invalid Stage 3 anomaly score for building {box_id}: {anomalies_path}")
        buildings.append({**box, "damage_grade": grade, "review_required": review, "anomaly_score": score})
    return before, after, buildings


def position_hint(bbox, width, height):
    cx = (bbox[0] + bbox[2]) / 2 / width
    cy = (bbox[1] + bbox[3]) / 2 / height
    row = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    col = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    return "center" if (row, col) == ("middle", "center") else f"{row} {col}"


def pad_square(image):
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), "black")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def outline_points(building):
    corners = building.get("rotated_corners")
    if (isinstance(corners, list) and len(corners) == 4
            and all(isinstance(point, list) and len(point) == 2 and all(
                type(coord) in (int, float) and math.isfinite(coord) for coord in point
            ) for point in corners)):
        return [tuple(point) for point in corners]
    x0, y0, x1, y1 = building["bbox_xyxy"]
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def build_overview(after_img, buildings):
    image = after_img.copy()
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(24, round(0.045 * min(image.size))))
    pad = 4
    for building in buildings:
        draw.polygon(outline_points(building), outline=OUTLINE, width=3)
    for building in buildings:
        text = str(building["box_id"])
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        width, height = right - left + 2 * pad, bottom - top + 2 * pad
        xmin, ymin, xmax, _ = building["bbox_xyxy"]
        x = min(max(0, (xmin + xmax) / 2 - width / 2), image.width - width)
        y = ymin - height if ymin >= height else ymin
        draw.rectangle((x, y, x + width, y + height), fill="black", outline=OUTLINE, width=2)
        draw.text((x + pad - left, y + pad - top), text, fill="white", font=font)
    return pad_square(image)


def build_closeup(before_img, after_img, building):
    x0, y0, x1, y1 = crop_bounds(building["bbox_xyxy"], after_img.size)
    side = PANEL_SIZE * 2 + PANEL_GAP
    canvas = Image.new("RGB", (side, side), "black")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=40)
    top = (side - PANEL_SIZE) // 2
    for index, (label, source) in enumerate((("BEFORE", before_img), ("AFTER", after_img))):
        crop = source.crop((x0, y0, x1, y1))
        panel = ImageOps.pad(crop, (PANEL_SIZE, PANEL_SIZE), color="black")
        scale = min(PANEL_SIZE / crop.width, PANEL_SIZE / crop.height)
        offset_x = (PANEL_SIZE - crop.width * scale) / 2
        offset_y = (PANEL_SIZE - crop.height * scale) / 2
        ImageDraw.Draw(panel).polygon(
            [((x - x0) * scale + offset_x, (y - y0) * scale + offset_y) for x, y in outline_points(building)],
            outline=OUTLINE, width=2,
        )
        left = index * (PANEL_SIZE + PANEL_GAP)
        canvas.paste(panel, (left, top))
        draw.text((left + PANEL_SIZE / 2, top - 16), label, fill="white", font=font, anchor="md")
    return canvas


def assessment_text(building):
    grade = building["damage_grade"]
    grade_text = "Unable to assess" if grade is None else f"Grade {grade} ({DISPLAY_LABELS[grade]}), provisional"
    review_text = "Review required" if building["review_required"] else "Review flag clear"
    if building["review_required"] is None:
        grade_text, review_text = "Grade unavailable", "No recorded review status"
    score = building["anomaly_score"]
    anomaly_text = "Anomaly score unavailable" if score is None else f"Anomaly score {score:.3f}"
    return f"{grade_text}. {review_text}. {anomaly_text}."


def overview_context(buildings, width, height):
    # Prefer recorded severity when the run has grades.
    ranked = sorted(buildings, key=lambda b: (-(b["damage_grade"] if b["damage_grade"] is not None else -1), b["box_id"]))
    order = "recorded grade"
    if all(b["review_required"] is None for b in buildings):
        ranked = sorted(buildings, key=lambda b: (b["anomaly_score"] is None, -(b["anomaly_score"] or 0), b["box_id"]))
        order = "anomaly score"
    lines = [
        "You are helping assess building damage after a disaster from satellite imagery.",
        "The image is the after-disaster satellite view. Each detected building is outlined "
        "in yellow and labeled with its ID number in a black box.",
        ASSESSMENT_NOTE,
        "",
        f"Buildings ordered by {order}, highest first ({len(buildings)} total):",
    ]
    lines += [
        f"- ID {b['box_id']} ({position_hint(b['bbox_xyxy'], width, height)}) — {assessment_text(b)}"
        for b in ranked
    ]
    lines += ["", "Refer to buildings by ID. If the image does not clearly show damage, say so."]
    return "\n".join(lines)


def closeup_context(building, width, height):
    return "\n".join([
        "You are helping assess building damage after a disaster from satellite imagery.",
        f"The image shows building {building['box_id']} only: before the disaster on the left, "
        "after on the right. The building's footprint is outlined in yellow in both halves.",
        f"Building {building['box_id']} is in the {position_hint(building['bbox_xyxy'], width, height)} "
        f"of the scene. {assessment_text(building)}",
        ASSESSMENT_NOTE,
        "",
        "Compare the two halves. If the after half does not clearly show damage, say so.",
    ])


def chat_messages(context, question, image_path, history=()):
    # Earlier turns stay text-only; only the current question carries an image.
    messages = [{"role": "system", "content": context}]
    for asked, answered in history:
        messages += [{"role": "user", "content": asked}, {"role": "assistant", "content": answered}]
    messages.append({"role": "user", "content": question, "images": [image_path]})
    return messages


def render_messages(messages):
    blocks = []
    for message in messages:
        header = f"[{message['role']}]"
        if "images" in message:
            header += f" (image: {', '.join(Path(path).name for path in message['images'])})"
        blocks.append(f"{header}\n{message['content']}")
    return "\n\n".join(blocks)


def ask_ollama(messages, model, url):
    payload = [
        {**message, "images": [base64.b64encode(Path(path).read_bytes()).decode("ascii") for path in message["images"]]}
        if "images" in message else message
        for message in messages
    ]
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/chat",
        data=json.dumps({
            "model": model, "messages": payload, "stream": True, "options": {"temperature": 0},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        # The first request also loads the model, which can take a while.
        response = urllib.request.urlopen(request, timeout=600)
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        try:
            detail = json.loads(body)["error"]
        except (ValueError, KeyError):
            detail = body or error.reason
        hint = f" Run: ollama pull {model}" if error.code == 404 else ""
        raise RuntimeError(f"Ollama error: {detail}.{hint}") from None
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Cannot reach Ollama at {url} ({error.reason}). Start the Ollama app or run: ollama serve"
        ) from None
    chunks = []
    with response:
        for line in response:
            part = json.loads(line)
            if "error" in part:
                raise RuntimeError(f"Ollama error: {part['error']}")
            text = part.get("message", {}).get("content", "")
            print(text, end="", flush=True)
            chunks.append(text)
    print()
    return "".join(chunks).strip()


def read_questions():
    print("Ask about the buildings, e.g. 'Which building looks most damaged?' or "
          "'What changed at building 9?'. Press Enter on an empty line to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not question:
            return
        yield question


def focus_building(question, buildings):
    match = BUILDING_PATTERN.search(question)
    if match is None:
        return None
    box_id = int(match.group(1))
    for building in buildings:
        if building["box_id"] == box_id:
            return building
    valid = ", ".join(str(b["box_id"]) for b in sorted(buildings, key=lambda b: b["box_id"]))
    raise ValueError(f"Question names building {box_id}, but the valid IDs are {valid}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="Run ID printed by the completed assessment pipeline.")
    parser.add_argument("-q", "--question", action="append",
                        help="Chat question; repeat for a multi-turn chat. Omit to chat interactively.")
    parser.add_argument("--output", type=Path, default=ROOT / "llavaContext")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the images and prompts without calling the model.")
    parser.add_argument("--model", default=config.LLAVA_MODEL)
    parser.add_argument("--ollama-url", default=config.OLLAMA_URL)
    args = parser.parse_args()

    try:
        before_img, after_img, buildings = load_run(args.run_id)
    except FileNotFoundError as error:
        parser.error(f"Cannot open run {args.run_id}: {error}")
    except (KeyError, TypeError, ValueError) as error:
        parser.error(f"Cannot load run {args.run_id}: {error}")
    if not buildings:
        print(f"Run {args.run_id} contains no detected buildings.")
        return
    width, height = after_img.size

    interactive = not args.question and not args.dry_run
    if args.question:
        questions = args.question
    elif args.dry_run:
        questions = [
            ("Which buildings have the highest recorded grades?" if any(b["review_required"] is not None for b in buildings)
             else "Which buildings have the highest anomaly scores?"),
            f"What changed at building {buildings[0]['box_id']}?",
        ]
    else:
        questions = read_questions()
    run_output = args.output / args.run_id
    run_output.mkdir(parents=True, exist_ok=True)
    output_dir = Path(mkdtemp(prefix="chat-", dir=run_output))
    print(f"Chat for {args.run_id}. Session files: {output_dir}")
    if not args.dry_run:
        print(f"Model: {args.model} via Ollama at {args.ollama_url}")

    history = []
    overview_path = output_dir / "overview.png"
    build_overview(after_img, buildings).save(overview_path)
    for question in questions:
        turn = len(history) + 1
        try:
            building = focus_building(question, buildings)
        except ValueError as error:
            if not interactive:
                raise
            print(error)
            continue
        if building is None:
            image_path = overview_path
            context = overview_context(buildings, width, height)
        else:
            image_path = output_dir / f"building_{building['box_id']}.png"
            build_closeup(before_img, after_img, building).save(image_path)
            context = closeup_context(building, width, height)
        messages = chat_messages(context, question, image_path, history)
        prompt_path = output_dir / f"turn_{turn}_prompt.txt"
        prompt_path.write_text(render_messages(messages) + "\n", encoding="utf-8")
        if args.dry_run:
            print(f"\n=== Turn {turn}: prompt {prompt_path.name} ===\n{render_messages(messages)}")
            history.append((question, f"<LLaVA's answer to turn {turn}>"))
            continue
        if not interactive:
            print(f"\nYou: {question}")
        if building is not None:
            print(f"Recorded assessment for building {building['box_id']}. {assessment_text(building)}")
        print(f"[Turn {turn}: image {image_path.name}, prompt {prompt_path.name}]")
        print("LLaVA: ", end="", flush=True)
        try:
            answer = ask_ollama(messages, args.model, args.ollama_url)
        except RuntimeError as error:
            print()
            raise SystemExit(error) from None
        (output_dir / f"turn_{turn}_answer.txt").write_text(answer + "\n", encoding="utf-8")
        history.append((question, answer))


if __name__ == "__main__":
    main()

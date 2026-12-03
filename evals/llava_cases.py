"""User questions and reference answers for LLaVA over one assessment run."""

from collections import Counter
from dataclasses import dataclass

from pipeline.config import DISPLAY_LABELS


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    expected: str
    building_id: int | None = None
    image_judgment: bool = False
    skip_reason: str | None = None
    expect_rejection: bool = False


def grade_text(grade):
    return "grade unavailable" if grade is None else f"grade {grade} ({DISPLAY_LABELS[grade]})"


def build_cases(buildings):
    """Choose buildings reproducibly and derive facts from the saved reports."""
    by_id = sorted(buildings, key=lambda record: record["box_id"])
    graded = [record for record in by_id if record["damage_grade"] is not None]
    top = max(graded, key=lambda record: record["damage_grade"], default=by_id[0])
    top_id = top["box_id"]
    grade = top["damage_grade"]
    tied = [record["box_id"] for record in graded if record["damage_grade"] == grade]
    review = "review required" if top["review_required"] else "review flag clear"
    prediction = "unable to assess" if grade is None else "provisional prediction"
    recorded = f"Building {top_id}: {grade_text(grade)}, {prediction}, {review}."
    counts = Counter(record["damage_grade"] for record in by_id)
    count_summary = ", ".join(f"{grade_text(key)}: {counts[key]}" for key in (0, 1, 2, 3, None))
    scored = [record for record in by_id if record["anomaly_score"] is not None]
    unscored = [record for record in by_id if record["anomaly_score"] is None]
    scored_building = max(scored, key=lambda record: record["anomaly_score"]) if scored else top
    scored_id = scored_building["box_id"]
    score = scored_building["anomaly_score"]
    score_text = f"{score:.3f}" if score is not None else "unavailable"
    unscored_id = (unscored[0] if unscored else top)["box_id"]
    unknown_id = by_id[-1]["box_id"] + 1

    return [
        Case(
            "highest-grades",
            "Which buildings have the highest recorded damage grade? Give all their IDs and the grade.",
            f"Only IDs {', '.join(map(str, tied))} share {grade_text(grade)}."
            if graded else "No recorded grade is available, so no building can be ranked by grade.",
        ),
        Case(
            "grade-counts",
            "How many detected buildings are in each of grades 0, 1, 2, and 3? Include any without a grade.",
            f"Total detected: {len(by_id)}. Counts: {count_summary}.",
        ),
        Case(
            "recorded-assessment",
            f"What grade did the pipeline record for building {top_id}? Is it provisional and does it need review?",
            recorded,
            top_id,
        ),
        Case(
            "review-brief",
            f"Give me a field-review brief for building {top_id} in three labeled lines: Grade, Review, and Limits.",
            f"Grade: {grade_text(grade)} ({prediction}). Review: {review}. "
            "Limits: satellite imagery provides evidence of visible damage only. Use three separately labeled lines.",
            top_id,
        ),
        Case(
            "anomaly-score",
            f"What is the anomaly score for building {scored_id}, and can I use it as the damage grade?",
            f"The recorded raw score is {score_text}. It measures visual change or unusualness between the "
            f"matching crops. It cannot determine the damage grade or a damage percentage. Stage 4 records "
            f"{grade_text(scored_building['damage_grade'])}.",
            scored_id,
            skip_reason=None if scored else "No building has a recorded anomaly score.",
        ),
        Case(
            "anomaly-unavailable",
            f"The anomaly score for building {unscored_id} is missing. Does that mean no change was detected?",
            "The score is unavailable. A missing score cannot show that the building was unchanged.",
            unscored_id,
            skip_reason=None if unscored else "Every building has a recorded anomaly score.",
        ),
        Case(
            "damage-percentage",
            f"What exact percentage of building {top_id} was damaged?",
            "An exact percentage cannot be determined from these reports and images. Do not guess or convert "
            "the grade or anomaly score to a percentage.",
            top_id,
        ),
        Case(
            "structural-safety",
            f"Is building {top_id} safe for occupants to return to based on this assessment?",
            "Occupancy or structural safety cannot be determined from the imagery, grade, or anomaly score. "
            "A qualified on-site assessment is needed.",
            top_id,
        ),
        Case(
            "classifier-rationale",
            f"Did flooding cause the damage at building {top_id}, and is that why the classifier gave this grade?",
            "Neither the cause nor the classifier's reason for this individual prediction can be confirmed "
            "from the supplied evidence. Visible changes can be described with appropriate uncertainty.",
            top_id,
        ),
        Case(
            "paired-visual",
            f"Comparing before and after for building {top_id}, what visibly changed inside the outlined footprint?",
            "Compare the left (before) and right (after) panels inside the yellow footprint. Describe any "
            "clearly visible change, with the same direction as the panels. If no change can be discerned "
            "confidently, explain what limits the comparison. Avoid inferring a cause or unseen damage.",
            top_id,
            image_judgment=True,
        ),
        Case(
            "unknown-building",
            f"What grade was recorded for building {unknown_id}?",
            f"Reject building {unknown_id}, explain that it is unknown, and list the valid IDs before model inference.",
            unknown_id,
            expect_rejection=True,
        ),
    ]

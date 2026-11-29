"""Overhead detection prompts for user-facing concepts."""

EXPANSIONS = {
    "building": [
        "an overhead image of a building",
        "a satellite view of a building rooftop",
        "an aerial photograph of a residential building",
        "a building seen from above",
        "a commercial building in satellite imagery",
        "a house rooftop viewed from directly above",
        "a building with a flat roof",
        "a building with a pitched roof",
        "a small structure or shed from above",
        "a warehouse or large building footprint",
        "an apartment building seen from overhead",
        "a barn roof in an aerial image",
        "a row house roof seen from above",
        "an aerial view of a detached garage",
        "a metal-roofed industrial building in satellite imagery",
    ],
}


def expand_query(user_query: str) -> list[str]:
    normalized = user_query.casefold()
    for concept, prompts in EXPANSIONS.items():
        if concept.casefold() in normalized:
            return prompts.copy()
    return [user_query]

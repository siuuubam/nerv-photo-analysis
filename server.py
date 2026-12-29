from fastapi.middleware.cors import CORSMiddleware

import main
from main import app
from trained_head import add_trained_head

# Websites allowed to call this service directly from the browser.
# Change the Vercel URL if yours is different.
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "https://photo-gallery-ervstar.vercel.app",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ---- Third opinion: the classifier trained in build_detector.py -------------------------------
# main.py stays untouched. These two wrappers add the trained head's score to the AI-detection
# result and mention it in the explanation. If the head file is missing they change nothing.
_original_detect = main.detect_ai_generated
_original_interpret = main.interpret_ai_detection


def detect_with_head(image):
    return add_trained_head(_original_detect(image), image)


def interpret_with_head(result):
    headline, explanation = _original_interpret(result)
    m3 = result.get("model_3")
    if m3:
        status = ("and it is counted in the verdict" if m3["counted"]
                  else "shown for comparison only, not counted in the verdict")
        explanation += f" Third opinion, {m3['name']}: {m3['artificial_score'] * 100:.0f}% chance of AI ({status})."
    return headline, explanation


main.detect_ai_generated = detect_with_head
main.interpret_ai_detection = interpret_with_head
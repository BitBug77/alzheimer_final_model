import html
import io
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras

from brain_mri_filter import BrainMRIFilter


MODEL_PATH = Path("best_model.keras")
CLASS_NAMES = [
    "Non Demented",
    "Mild Dementia",
    "Moderate Dementia",
    "Very Mild Dementia",
]
IMAGE_SIZE = (128, 128)
HOST = "127.0.0.1"
PORT = 8000


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")
    return keras.models.load_model(MODEL_PATH)


MODEL = load_model()
MRI_FILTER = BrainMRIFilter()


def preprocess_image(raw_bytes):
    image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    preview = image.copy()
    image = image.resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    return preview, array


def predict_image(raw_bytes):
    preview, batch = preprocess_image(raw_bytes)
    predictions = MODEL.predict(batch, verbose=0)[0]
    best_index = int(np.argmax(predictions))
    confidence = float(predictions[best_index]) * 100
    return {
        "preview": preview,
        "label": CLASS_NAMES[best_index],
        "confidence": confidence,
        "scores": list(zip(CLASS_NAMES, predictions)),
    }


def validate_brain_mri(raw_bytes):
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        result = MRI_FILTER.predict(Path(tmp.name))
    return {
        "accepted": result.accepted,
        "confidence": result.confidence * 100,
        "summary": result.summary,
        "feature_similarity": result.feature_similarity * 100,
        "symmetry": result.symmetry,
        "final_score": result.final_score * 100,
        "final_threshold": result.final_threshold * 100,
        "backend": result.backend,
    }


def render_page(result=None, validation=None, error=None):
    if validation:
        state_class = "passed" if validation["accepted"] else "blocked"
        state_label = "Brain MRI confirmed" if validation["accepted"] else "Validation blocked"
        validation_block = f"""
        <section class="card validation-card {state_class}">
          <p class="eyebrow">Validation</p>
          <h2>{html.escape(state_label)}</h2>
          <p class="confidence">{html.escape(validation["summary"])}</p>
          <div class="scores">
            <div class="score-row">
              <div class="score-label">Feature similarity</div>
              <div class="score-bar"><span style="width:{validation['feature_similarity']:.2f}%"></span></div>
              <div class="score-value">{validation['feature_similarity']:.2f}%</div>
            </div>
            <div class="score-row">
              <div class="score-label">Symmetry</div>
              <div class="score-bar"><span style="width:{max(0.0, validation['symmetry']) * 100:.2f}%"></span></div>
              <div class="score-value">{validation['symmetry']:.2f}</div>
            </div>
            <div class="score-row">
              <div class="score-label">Final score</div>
              <div class="score-bar"><span style="width:{validation['final_score']:.2f}%"></span></div>
              <div class="score-value">{validation['final_score']:.2f}%</div>
            </div>
          </div>
          <p class="note">Detector backend: <code>{html.escape(validation['backend'])}</code>. Current pass threshold: <code>{validation['final_threshold']:.2f}%</code>.</p>
        </section>
        """
    else:
        validation_block = ""

    if result:
        probabilities = "\n".join(
            f"""
            <div class="score-row">
              <div class="score-label">{html.escape(label)}</div>
              <div class="score-bar"><span style="width:{score * 100:.2f}%"></span></div>
              <div class="score-value">{score * 100:.2f}%</div>
            </div>
            """
            for label, score in result["scores"]
        )
        image_block = f"""
        <section class="card result-card">
          <div class="preview-wrap">
            <img class="preview" src="data:image/png;base64,{image_to_base64(result['preview'])}" alt="Uploaded MRI preview" />
          </div>
          <div class="result-copy">
            <p class="eyebrow">Prediction</p>
            <h2>{html.escape(result["label"])}</h2>
            <p class="confidence">Confidence: {result["confidence"]:.2f}%</p>
            <div class="scores">{probabilities}</div>
          </div>
        </section>
        """
    else:
        image_block = ""

    error_block = f'<p class="error">{html.escape(error)}</p>' if error else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Alzheimer MRI Classifier</title>
  <style>
    :root {{
      --bg: #f3efe6;
      --panel: #fffaf1;
      --ink: #1f2a2e;
      --accent: #236a5f;
      --accent-soft: #cde6df;
      --line: #dccfb9;
      --error: #9f2f2f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(35, 106, 95, 0.18), transparent 28%),
        linear-gradient(135deg, #f7f2e8, var(--bg));
      min-height: 100vh;
    }}
    .shell {{
      max-width: 960px;
      margin: 0 auto;
      padding: 40px 20px 56px;
    }}
    .hero {{
      margin-bottom: 28px;
    }}
    h1 {{
      margin: 0 0 10px;
      font-size: clamp(2.2rem, 5vw, 4rem);
      line-height: 0.95;
    }}
    .hero p {{
      max-width: 680px;
      font-size: 1.05rem;
      line-height: 1.6;
    }}
    .card {{
      background: rgba(255, 250, 241, 0.92);
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: 0 20px 50px rgba(55, 43, 17, 0.08);
      padding: 24px;
      backdrop-filter: blur(8px);
    }}
    form {{
      display: grid;
      gap: 16px;
    }}
    .upload {{
      border: 2px dashed var(--line);
      border-radius: 18px;
      padding: 22px;
      background: rgba(255, 255, 255, 0.55);
    }}
    input[type="file"] {{
      width: 100%;
      font-size: 1rem;
    }}
    button {{
      width: fit-content;
      padding: 12px 18px;
      border: 0;
      border-radius: 999px;
      background: var(--accent);
      color: white;
      font-size: 1rem;
      cursor: pointer;
    }}
    .error {{
      color: var(--error);
      font-weight: bold;
    }}
    .result-card {{
      display: grid;
      grid-template-columns: minmax(240px, 320px) 1fr;
      gap: 24px;
      margin-top: 24px;
      align-items: start;
    }}
    .validation-card {{
      margin-top: 24px;
    }}
    .validation-card.passed {{
      border-color: #99c4b1;
    }}
    .validation-card.blocked {{
      border-color: #d8a0a0;
    }}
    .preview-wrap {{
      padding: 12px;
      background: white;
      border-radius: 18px;
      border: 1px solid var(--line);
    }}
    .preview {{
      width: 100%;
      display: block;
      border-radius: 12px;
    }}
    .eyebrow {{
      margin: 0 0 6px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 0.75rem;
      color: #6f7569;
    }}
    h2 {{
      margin: 0;
      font-size: 2rem;
    }}
    .confidence {{
      font-size: 1.1rem;
      margin-bottom: 20px;
    }}
    .scores {{
      display: grid;
      gap: 12px;
    }}
    .score-row {{
      display: grid;
      grid-template-columns: 150px 1fr 78px;
      gap: 12px;
      align-items: center;
      font-size: 0.95rem;
    }}
    .score-bar {{
      height: 12px;
      border-radius: 999px;
      background: var(--accent-soft);
      overflow: hidden;
    }}
    .score-bar span {{
      display: block;
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), #3d9788);
    }}
    .note {{
      margin-top: 18px;
      color: #5a6258;
      font-size: 0.95rem;
    }}
    @media (max-width: 700px) {{
      .result-card {{
        grid-template-columns: 1fr;
      }}
      .score-row {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <h1>Alzheimer MRI Classifier</h1>
      <p>Upload an MRI image to run it through your saved Keras model and view the predicted class with per-class confidence scores.</p>
    </section>
    <section class="card">
      <form method="post" enctype="multipart/form-data">
        <label class="upload">
          <strong>Select an image</strong>
          <p>Accepted formats depend on Pillow, so standard JPG and PNG files work well here.</p>
          <input type="file" name="image" accept="image/*" required />
        </label>
        <button type="submit">Run Prediction</button>
      </form>
      {error_block}
      <p class="note">This UI uses <code>{html.escape(str(MODEL_PATH))}</code> with the project virtual environment at <code>{html.escape(os.environ.get("VIRTUAL_ENV", "venv"))}</code>.</p>
    </section>
    {validation_block}
    {image_block}
  </main>
</body>
</html>
"""


def image_to_base64(image):
    import base64

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class AppHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond(render_page())

    def do_POST(self):
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self.respond(render_page(error="Please upload an image using the form."), status=HTTPStatus.BAD_REQUEST)
            return

        boundary = content_type.split("boundary=")[-1].encode()
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        parts = body.split(b"--" + boundary)

        image_bytes = None
        for part in parts:
            if b'name="image"' not in part:
                continue
            header_end = part.find(b"\r\n\r\n")
            if header_end == -1:
                continue
            image_bytes = part[header_end + 4:].rstrip(b"\r\n-")
            break

        if not image_bytes:
            self.respond(render_page(error="No image file was received."), status=HTTPStatus.BAD_REQUEST)
            return

        try:
            validation = validate_brain_mri(image_bytes)
        except Exception as exc:
            self.respond(render_page(error=f"Validation failed: {exc}"), status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if not validation["accepted"]:
            self.respond(render_page(validation=validation, error="This image did not pass the brain MRI validation step, so Alzheimer classification was not run."))
            return

        try:
            result = predict_image(image_bytes)
        except Exception as exc:
            self.respond(render_page(validation=validation, error=f"Prediction failed: {exc}"), status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self.respond(render_page(result=result, validation=validation))

    def log_message(self, format, *args):
        return

    def respond(self, html_text, status=HTTPStatus.OK):
        body = html_text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"Serving on http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()

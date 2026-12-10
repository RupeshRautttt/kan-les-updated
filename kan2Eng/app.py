"""Flask entry point. Uploads stay in memory and are never written to disk."""
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from config import MAX_UPLOAD_BYTES
from kannada_lens.service import VisionService

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
service = VisionService()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify(service.status())


def _uploaded_image():
    """Return (file, error_response) for the shared upload validation."""
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return None, (jsonify(error="Choose an image first."), 400)
    if not (upload.mimetype or "").startswith("image/"):
        return None, (jsonify(error="Only image files are accepted."), 415)
    return upload, None


@app.post("/api/process")
def process():
    upload, problem = _uploaded_image()
    if problem:
        return problem
    try:
        return jsonify(service.process(
            upload.read(), request.form.get("engine", ""),
            request.form.get("contrast") == "true", request.form.get("live") == "true",
        ))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 503


@app.post("/api/compare")
def compare():
    """Run several recognition engines on one image, without translation."""
    upload, problem = _uploaded_image()
    if problem:
        return problem
    engines = [name for name in request.form.getlist("engines") if name]
    try:
        return jsonify(service.compare(upload.read(), engines or None))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 503


@app.errorhandler(RequestEntityTooLarge)
def too_large(_error):
    return jsonify(error=f"Image is too large. Maximum upload is {MAX_UPLOAD_BYTES // 1024 // 1024} MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)

from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, session, abort
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import base64
import os
import sqlite3
import re
import secrets
import mimetypes
from datetime import datetime, timedelta
from functools import wraps
from config import config
import io
import torch
import numpy as np
from urllib.parse import urlparse
from PIL.ExifTags import TAGS
from dotenv import load_dotenv
from google import genai
from google.genai import types
 
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from inference import load_model, predict as run_model_prediction, preprocess

load_dotenv()

# =========================================================
# ENVIRONMENT VALIDATION
# =========================================================

def validate_environment():
    """Ensure critical environment variables are set."""
    if not os.environ.get('GEMINI_API_KEY') and not os.environ.get('GOOGLE_API_KEY'):
        app.logger.warning('No Gemini API key configured; AI analysis will be unavailable.')

app = Flask(__name__)
validate_environment()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
app.config.from_object(config[os.environ.get('FLASK_ENV', 'default')])
if os.environ.get('FLASK_ENV') == 'production' and not app.config.get('SECRET_KEY'):
    raise RuntimeError('SECRET_KEY must be set when FLASK_ENV=production')
app.config['UPLOAD_FOLDER'] = os.path.abspath(app.config['UPLOAD_FOLDER'])
app.config['DATABASE'] = os.path.abspath(app.config['DATABASE'])
app.config['MODEL_PATH'] = os.path.abspath(app.config['MODEL_PATH'])
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.dirname(app.config['DATABASE']), exist_ok=True)
Image.MAX_IMAGE_PIXELS = 25_000_000

if os.environ.get('FLASK_ENV') == 'production':
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

# =========================================================
# LLM API Key and Client Setup
# =========================================================

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# =========================================================
# LOAD AI MODEL
# =========================================================

MODEL_PATH = app.config['MODEL_PATH']

if not os.path.exists(MODEL_PATH):
    app.logger.error(
        "Model file '%s' not found. Run `python scripts/download_model.py` during build.",
        MODEL_PATH,
    )
    raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")

print(f"Loading model on {DEVICE} ...")
model, model_cfg, preproc_cfg = load_model(MODEL_PATH, device=DEVICE)
print("Model ready.")

@app.route("/health", methods=["GET"])
def health():
    """Simple health-check endpoint for Render and uptime monitors."""
    return jsonify({
        "status": "ok",
        "device": DEVICE,
        "model_loaded": model is not None,
    })
 
def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if not session.get('user_id'):
            if request.path.startswith('/api') or request.path == '/upload':
                return jsonify({'error': 'Login required'}), 401
            return redirect(url_for('login', next=request.path))
        return view(*args, **kwargs)
    return wrapped_view

 
@app.route("/predict", methods=["POST"])
@login_required
def predict_route():
    """
    Accept an image and return a binary forgery-mask PNG.
    Authenticated users only.
 
    Two ways to send the image:
      1. Multipart form-data  →  key = "file"
      2. JSON body            →  { "image": "<base64-encoded bytes>" }
    """
    try:
        # ── Read incoming image ───────────────────────────────────────────────────
        json_data = request.get_json(silent=True) if request.is_json else {}
        if "file" in request.files:
            img = Image.open(request.files["file"].stream)
        elif json_data and json_data.get("image"):
            img_bytes = base64.b64decode(json_data["image"])
            img = Image.open(io.BytesIO(img_bytes))
        else:
            return jsonify({"error": "No image provided. Send a 'file' field or a JSON 'image' (base64)."}), 400
        
        original_size = img.size  # (W, H) — kept to resize mask back
        
        # ── Preprocess → infer ────────────────────────────────────────────────────
        tensor = preprocess(img, model_cfg["image_size"],
                            preproc_cfg["mean"], preproc_cfg["std"])
        mask, prob = run_model_prediction(model, tensor, model_cfg, DEVICE)
        
        # ── Resize mask back to original dimensions ───────────────────────────────
        mask_pil = Image.fromarray(mask).resize(original_size, Image.NEAREST)
        
        # ── Return mask as PNG ────────────────────────────────────────────────────
        buf = io.BytesIO()
        mask_pil.save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")
    except UnidentifiedImageError:
        return jsonify({"error": "Invalid or corrupted image file."}), 400
    except Exception as exc:
        app.logger.exception("Mask prediction failed")
        return jsonify({"error": "Unable to process image."}), 500

def predict_tampering(image: Image.Image):
    """Analyze image for tampering and return masks + confidence score."""
    image = image.convert("RGB")
    orig_w, orig_h = image.size

    tensor = preprocess(
        image,
        model_cfg["image_size"],
        preproc_cfg["mean"],
        preproc_cfg["std"],
    )
    mask, prob = run_model_prediction(model, tensor, model_cfg, DEVICE)

    threshold = float(model_cfg.get("threshold", 0.5))
    min_area_ratio = float(model_cfg.get("min_tampered_area_ratio", 0.001))
    suspicious_pixels = prob >= threshold
    suspicious_area = float(suspicious_pixels.mean())
    peak_score = float(prob.max())
    tampered = suspicious_area >= min_area_ratio

    if tampered:
        confidence = float(prob[suspicious_pixels].mean())
    else:
        confidence = 1.0 - peak_score

    mask_img = Image.fromarray(mask).resize((orig_w, orig_h), Image.NEAREST)
    img_np = np.array(image)
    mask_resized = np.array(mask_img)
    overlay = img_np.copy()
    overlay[mask_resized > 0] = [255, 0, 0]

    blended = (img_np * 0.7 + overlay * 0.3).astype(np.uint8)
    overlay_img = Image.fromarray(blended)

    return {
        "score": confidence,
        "peak_score": peak_score,
        "suspicious_area": suspicious_area,
        "tampered": tampered,
        "mask": mask_img,
        "overlay": overlay_img
    }

ALLOWED_EXTENSIONS = app.config['ALLOWED_EXTENSIONS']
ALLOWED_PIL_FORMATS = {'JPEG', 'PNG', 'TIFF'}
BROWSER_PREVIEW_EXTENSIONS = {'jpg', 'jpeg', 'png', 'tif', 'tiff'}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
LOGIN_ATTEMPTS = {}  # WARNING: Lost on app restart; use database for production
MAX_LOGIN_ATTEMPTS = 5
LOGIN_WINDOW = timedelta(minutes=15)

def normalize_email(email):
    """Normalize email for consistent lookups."""
    return email.strip().lower() if email else ''

def calculate_risk_level(tampered, confidence):
    """Calculate risk level based on tampering status and confidence."""
    if not tampered:
        return 'Low'
    if confidence >= 75:
        return 'High'
    if confidence >= 50:
        return 'Medium'
    return 'Low'
MAX_FIELD_LENGTHS = {
    "name": 80,
    "email": 254,
    "subject": 120,
    "message": 2000,
}

def get_db_connection():
    db_path = app.config['DATABASE']
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database with required tables if they don't exist."""
    try:
        conn = get_db_connection()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS contact_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                email TEXT NOT NULL,
                subject TEXT,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()
        app.logger.info('Database initialized successfully.')
    except sqlite3.Error as exc:
        app.logger.error(f'Database initialization failed: {exc}')
        raise

def get_csrf_token():
    token = session.get('csrf_token')
    if not token:
        token = secrets.token_urlsafe(32)
        session['csrf_token'] = token
    return token

@app.context_processor
def inject_security_helpers():
    return {'csrf_token': get_csrf_token}

def validate_csrf():
    token = (
        request.form.get('csrf_token')
        or request.headers.get('X-CSRFToken')
        or request.headers.get('X-CSRF-Token')
    )
    if not token or not secrets.compare_digest(token, session.get('csrf_token', '')):
        abort(400)

@app.before_request
def protect_state_changing_requests():
    if request.method in {'POST', 'PUT', 'PATCH', 'DELETE'}:
        validate_csrf()

@app.after_request
def add_security_headers(response):
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('X-Frame-Options', 'SAMEORIGIN')
    response.headers.setdefault('Referrer-Policy', 'strict-origin-when-cross-origin')
    response.headers.setdefault(
        'Content-Security-Policy',
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'self'; frame-ancestors 'self'"
    )
    return response

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def is_valid_email(email):
    return bool(email and len(email) <= MAX_FIELD_LENGTHS["email"] and EMAIL_RE.match(email))

def is_strong_password(password):
    return (
        len(password) >= 8
        and any(char.islower() for char in password)
        and any(char.isupper() for char in password)
        and any(char.isdigit() for char in password)
    )

def login_key(email):
    return f"{request.remote_addr or 'unknown'}:{email}"

def too_many_login_attempts(email):
    key = login_key(email)
    now = datetime.now()
    attempts = [ts for ts in LOGIN_ATTEMPTS.get(key, []) if now - ts < LOGIN_WINDOW]
    LOGIN_ATTEMPTS[key] = attempts
    return len(attempts) >= MAX_LOGIN_ATTEMPTS

def record_failed_login(email):
    key = login_key(email)
    LOGIN_ATTEMPTS.setdefault(key, []).append(datetime.now())

def clear_failed_logins(email):
    LOGIN_ATTEMPTS.pop(login_key(email), None)

def safe_upload_path(filename):
    upload_folder = os.path.abspath(app.config['UPLOAD_FOLDER'])
    filepath = os.path.abspath(os.path.join(upload_folder, filename))
    if os.path.commonpath([upload_folder, filepath]) != upload_folder:
        raise ValueError("Invalid upload path.")
    return filepath

def unique_upload_filename(original_filename):
    safe_name = secure_filename(original_filename)
    if not safe_name:
        raise ValueError("Invalid filename.")
    _, extension = os.path.splitext(safe_name)
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(8)}{extension.lower()}"

def open_verified_image(filepath):
    try:
        with Image.open(filepath) as candidate:
            candidate.verify()
        image = Image.open(filepath)
        image.load()
        if image.format not in ALLOWED_PIL_FORMATS:
            raise ValueError(
                "The uploaded file is not a valid supported image. Allowed: JPG, JPEG, PNG, TIFF."
            )
        return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded file is not a valid supported image.") from exc

def get_font(size, bold=False):
    font_names = [
        "arialbd.ttf" if bold else "arial.ttf",
        "segoeuib.ttf" if bold else "segoeui.ttf",
    ]

    for font_name in font_names:
        font_path = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", font_name)
        if os.path.exists(font_path):
            return ImageFont.truetype(font_path, size)

    return ImageFont.load_default()

def draw_wrapped_text(draw, text, position, font, fill, max_width, line_spacing=8, justify=False):
    x, y = position
    words = text.split()
    lines = []
    current_line = ""

    for word in words:
        test_line = f"{current_line} {word}".strip()
        if draw.textbbox((0, 0), test_line, font=font)[2] <= max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word

    if current_line:
        lines.append(current_line)

    for index, line in enumerate(lines):
        is_last_line = index == len(lines) - 1
        if justify and not is_last_line and line.strip():
            draw_justified_line(draw, line, (x, y), font, fill, max_width)
        else:
            draw.text((x, y), line, font=font, fill=fill)
        y += font.size + line_spacing

    return y


def draw_justified_line(draw, line, position, font, fill, max_width):
    words = line.split()
    if len(words) == 1:
        draw.text(position, line, font=font, fill=fill)
        return

    total_words_width = 0
    for word in words:
        total_words_width += draw.textbbox((0, 0), word, font=font)[2]

    space_count = len(words) - 1
    space_width = (max_width - total_words_width) / space_count
    x, y = position

    for i, word in enumerate(words):
        draw.text((x, y), word, font=font, fill=fill)
        word_width = draw.textbbox((0, 0), word, font=font)[2]
        x += word_width
        if i < space_count:
            x += space_width


def upload_url_to_path(image_url):
    filename = os.path.basename(urlparse(image_url or "").path)
    filename = secure_filename(filename)

    if not filename:
        raise ValueError("Missing report image.")

    filepath = safe_upload_path(filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Report image not found: {filename}")

    return filepath

def generate_llm_analysis(report_data, tampered, confidence, risk_level):
    """Generate AI analysis of tampering detection using Gemini."""
    if not gemini_client:
        raise RuntimeError("Gemini API key is not configured.")

    overlay_image = report_data.get("overlay_image") or report_data.get("mask_image")
    if not overlay_image:
        raise ValueError("Report image is missing for Gemini analysis.")

    try:
        overlay_path = upload_url_to_path(overlay_image)
        with open(overlay_path, "rb") as image_file:
            image_bytes = image_file.read()

        mime_type = mimetypes.guess_type(overlay_path)[0] or "image/png"
        suspicious_area = report_data.get("suspicious_area")
        suspicious_area_text = (
            f"{float(suspicious_area):.2f}%"
            if suspicious_area not in [None, ""]
            else "not provided"
        )
        result_text = "tampered" if tampered else "authentic"

        prompt = (
            "You are a digital forensics assistant creating a concise analysis summary for an "
            "image tampering detection result. Use only the provided model output and visible "
            "evidence. Do not overstate certainty.\n\n"
            f"Detection result: {result_text}\n"
            f"Confidence score: {confidence:.1f}%\n"
            f"Risk level: {risk_level}\n"
            f"Suspicious area: {suspicious_area_text}\n\n"
            "Write 2-3 clear, professional sentences. Mention the highlighted region when visible, "
            "describe what the model output indicates, and end with a cautious conclusion." 
        )

        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt
            ]
        )

        analysis = (response.text or "").strip()
        if not analysis:
            raise RuntimeError("Gemini returned an empty analysis.")
        return analysis
    except FileNotFoundError as exc:
        app.logger.exception("Report image file not found")
        raise RuntimeError("Report image not found for analysis.") from exc
    except Exception as exc:
        app.logger.exception("Gemini report analysis failed")
        raise RuntimeError("Unable to generate Gemini analysis.") from exc

def get_image_metadata(filepath, image):
    stat = os.stat(filepath)
    metadata = {
        "file_name": os.path.basename(filepath),
        "file_size_kb": round(stat.st_size / 1024, 2),
        "file_format": image.format or "Unknown",
        "image_mode": image.mode,
        "dimensions": f"{image.width} x {image.height}",
        "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:
        exif = image.getexif()
        for tag_id, value in exif.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag in {"Make", "Model", "DateTime", "DateTimeOriginal", "Software", "Orientation"}:
                metadata[str(tag)] = str(value)
    except Exception:
        pass

    return metadata

def make_browser_preview(image, source_filename):
    """Convert image to PNG if needed for browser preview compatibility."""
    extension = source_filename.rsplit('.', 1)[1].lower() if '.' in source_filename else ''

    if extension in BROWSER_PREVIEW_EXTENSIONS:
        return source_filename

    preview_filename = "preview_" + source_filename.rsplit('.', 1)[0] + ".png"
    preview_filepath = safe_upload_path(preview_filename)
    image.convert("RGB").save(preview_filepath, format="PNG")

    return preview_filename

def make_report_pdf(report_data):
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)

    title_font = get_font(42, bold=True)
    section_font = get_font(24, bold=True)
    body_font = get_font(21)
    small_font = get_font(18)

    tampered = bool(report_data.get("tampering_detected"))
    confidence = float(report_data.get("confidence", 0))
    risk_level = report_data.get("risk_level") or (
        "High" if tampered and confidence >= 75
        else "Medium" if tampered and confidence >= 50
        else "Low"
    )

    result_text = "Tampered/Modified" if tampered else "Original/Authentic"
    analysis_text = report_data.get("ai_analysis_text") or generate_llm_analysis(report_data, tampered, confidence, risk_level)

    margin = 80
    page_width = 1240
    content_width = page_width - (margin * 2)
    black = (17, 17, 17)
    dark_gray = (64, 64, 64)
    line_gray = (170, 170, 170)
    light_gray = (242, 242, 242)
    y = 65

    def centered_text(text, y_pos, font, fill=black):
        bbox = draw.textbbox((0, 0), text, font=font)
        draw.text(((page_width - (bbox[2] - bbox[0])) / 2, y_pos), text, font=font, fill=fill)

    def draw_section_title(title, y_pos):
        draw.text((margin, y_pos), title.upper(), font=section_font, fill=black)
        y_pos += 34
        draw.line((margin, y_pos, page_width - margin, y_pos), fill=line_gray, width=2)
        return y_pos + 22

    def draw_table(rows, y_pos, label_width=270, row_height=42):
        table_x = margin
        table_w = content_width
        value_width = table_w - label_width

        for index, (label, value) in enumerate(rows):
            fill = light_gray if index % 2 == 0 else "white"
            draw.rectangle(
                (table_x, y_pos, table_x + table_w, y_pos + row_height),
                fill=fill,
                outline=line_gray
            )
            draw.line(
                (table_x + label_width, y_pos, table_x + label_width, y_pos + row_height),
                fill=line_gray,
                width=1
            )
            draw.text((table_x + 14, y_pos + 10), str(label), font=small_font, fill=black)

            value_text = str(value) if value not in [None, ""] else "Not available"
            draw.text((table_x + label_width + 14, y_pos + 10), value_text[:95], font=small_font, fill=dark_gray)
            y_pos += row_height

        return y_pos + 28

    centered_text("RESULT REPORT", y, title_font)
    y += 58
    centered_text("Image Tampering Detection Analysis", y, body_font, dark_gray)
    y += 50
    draw.line((margin, y, page_width - margin, y), fill=black, width=3)
    y += 38

    metadata = report_data.get("metadata") or {}
    y = draw_section_title("Report Summary", y)
    y = draw_table([
        ("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("File Name", metadata.get("file_name")),
        ("Detection Result", result_text),
        ("Risk Level", risk_level),
        ("Confidence Score", f"{confidence:.1f}%"),
    ], y)

    y = draw_section_title("Analysis", y)
    y = draw_wrapped_text(
        draw,
        analysis_text,
        (margin, y),
        body_font,
        dark_gray,
        content_width,
        line_spacing=8,
        justify=True
    )
    y += 34

    y = draw_section_title("Visualization", y)

    evidence = [
        ("Original Image", report_data.get("original_image")),
        ("Mask", report_data.get("mask_image")),
        ("Overlay", report_data.get("overlay_image")),
    ]

    image_w = 320
    image_h = 300
    gap = 60
    x = margin

    for label, image_url in evidence:
        draw.rectangle(
            (x, y, x + image_w, y + image_h),
            outline=line_gray,
            width=2,
            fill="white"
        )

        try:
            evidence_img = Image.open(upload_url_to_path(image_url)).convert("RGB")
            evidence_img = ImageOps.contain(evidence_img, (image_w - 24, image_h - 24))
            px = x + (image_w - evidence_img.width) // 2
            py = y + (image_h - evidence_img.height) // 2
            page.paste(evidence_img, (px, py))
        except Exception:
            draw.text((x + 40, y + 135), "Image unavailable", font=small_font, fill=dark_gray)

        label_width = draw.textbbox((0, 0), label, font=small_font)[2]
        draw.text((x + (image_w - label_width) / 2, y + image_h + 14), label, font=small_font, fill=black)
        x += image_w + gap

    y += image_h + 70
    if metadata:
        y = draw_section_title("Image Metadata", y)
        metadata_items = [
            ("File Name", metadata.get("file_name")),
            ("File Size", f"{metadata.get('file_size_kb')} KB" if metadata.get("file_size_kb") is not None else None),
            ("File Format", metadata.get("file_format")),
            ("Dimensions", metadata.get("dimensions")),
            ("Image Mode", metadata.get("image_mode")),
            ("Uploaded At", metadata.get("uploaded_at")),
            ("Camera Make", metadata.get("Make")),
            ("Camera Model", metadata.get("Model")),
            ("Original Date", metadata.get("DateTimeOriginal") or metadata.get("DateTime")),
            ("Software", metadata.get("Software")),
        ]
        y = draw_table(metadata_items, y)

    footer_text = "Generated by TamperDetect AI System"
    footer_bbox = draw.textbbox((0, 0), footer_text, font=small_font)
    draw.line((margin, 1688, page_width - margin, 1688), fill=line_gray, width=1)
    draw.text(
        ((page_width - (footer_bbox[2] - footer_bbox[0])) / 2, 1710),
        footer_text,
        font=small_font,
        fill=dark_gray
    )

    pdf_buffer = io.BytesIO()
    page.save(pdf_buffer, format="PDF", resolution=150.0)
    pdf_buffer.seek(0)
    return pdf_buffer

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/home')
@login_required
def home():
    return render_template('index.html')

@app.route('/features')
@login_required
def features():
    return render_template('features.html')

@app.route('/how-it-works')
@login_required
def how_it_works():
    return render_template('how-it-works.html')

@app.route('/about')
@login_required
def about():
    return render_template('about.html')

@app.route('/contact')
@login_required
def contact():
    return render_template('contact.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'GET':
        session.clear()

    if request.method == 'POST':
        email = normalize_email(request.form.get('email', ''))
        password = request.form.get('password', '')

        if not is_valid_email(email) or not password:
            error = 'Invalid email or password.'
        elif too_many_login_attempts(email):
            error = 'Too many login attempts. Please wait and try again.'
        else:
            conn = get_db_connection()
            user = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
            conn.close()

            if user and check_password_hash(user['password_hash'], password):
                session.clear()
                session['user_id'] = user['id']
                session['user_name'] = user['name']
                get_csrf_token()
                clear_failed_logins(email)
                next_page = request.args.get('next')
                if next_page and next_page.startswith('/') and not next_page.startswith('//'):
                    return redirect(next_page)
                return redirect(url_for('home'))

            record_failed_login(email)
            error = 'Invalid email or password.'

    return render_template('login.html', error=error)

@app.route('/register', methods=['GET', 'POST'])
def register():
    error = None

    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = normalize_email(request.form.get('email', ''))
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not name or not email or not password:
            error = 'Please fill in all required fields.'
        elif len(name) > MAX_FIELD_LENGTHS["name"] or not is_valid_email(email):
            error = 'Please enter a valid name and email address.'
        elif password != confirm_password:
            error = 'Passwords do not match.'
        elif not is_strong_password(password):
            error = 'Password must be at least 8 characters and include uppercase, lowercase, and a number.'
        else:
            try:
                conn = get_db_connection()
                cursor = conn.execute(
                    'INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)',
                    (name, email, generate_password_hash(password), datetime.now().isoformat(timespec='seconds'))
                )
                conn.commit()
                session.clear()
                session['user_id'] = cursor.lastrowid
                session['user_name'] = name
                get_csrf_token()
                return redirect(url_for('home'))
            except sqlite3.IntegrityError:
                error = 'An account with this email already exists.'
            finally:
                if 'conn' in locals():
                    conn.close()

    return render_template('register.html', error=error)

@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/upload', methods=['POST'])
@login_required
def upload_file():
    """Handle image upload and tampering detection."""
    filepath = None
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
 
        file = request.files['file']
 
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
 
        if not allowed_file(file.filename):
            allowed = ', '.join(sorted(ALLOWED_EXTENSIONS)).upper()
            return jsonify({'error': f'Invalid file type. Allowed: {allowed}'}), 400
 
        # Save uploaded file
        filename  = unique_upload_filename(file.filename)
        filepath  = safe_upload_path(filename)
 
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)
 
        image = open_verified_image(filepath)
        metadata = get_image_metadata(filepath, image)
        original_preview_filename = make_browser_preview(image, filename)
        prediction = predict_tampering(image)

        confidence = round(prediction["score"] * 100, 2)
        tampered = prediction["tampered"]

        # Save detection artifacts
        mask_filename = "mask_" + filename.rsplit('.', 1)[0] + ".png"
        mask_filepath = safe_upload_path(mask_filename)
        prediction["mask"].save(mask_filepath)

        overlay_filename = "overlay_" + filename.rsplit('.', 1)[0] + ".png"
        overlay_filepath = safe_upload_path(overlay_filename)
        prediction["overlay"].save(overlay_filepath)

        detection_result = {
            "success": True,
            "original_image": f"/uploads/{original_preview_filename}",
            "mask_image": f"/uploads/{mask_filename}",
            "overlay_image": f"/uploads/{overlay_filename}",
            "confidence": confidence,
            "suspicious_area": round(prediction["suspicious_area"] * 100, 3),
            "tampering_detected": tampered,
            "metadata": metadata,
            "message": "Tampered/Modified" if tampered else "Original/Authentic"
        }

        return jsonify(detection_result), 200
    except ValueError as exc:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        app.logger.warning(f'Upload validation failed: {exc}')
        return jsonify({'error': str(exc)}), 400
    except UnidentifiedImageError:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': 'The uploaded file is not a valid image.'}), 400
    except OSError as exc:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        app.logger.exception('File system error during upload')
        return jsonify({'error': 'Unable to save uploaded file.'}), 500
    except Exception as exc:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        app.logger.exception("Upload analysis failed")
        return jsonify({'error': 'Unable to analyze the uploaded image.'}), 500
 
 
@app.route('/uploads/<path:filename>')
@login_required
def serve_upload(filename):
    """Serve uploaded / processed images back to the browser."""
    safe_name = secure_filename(os.path.basename(filename))
    if safe_name != filename:
        abort(404)
    filepath = safe_upload_path(safe_name)
    if not os.path.exists(filepath):
        abort(404)
    return send_file(filepath)

@app.route('/ai-analysis', methods=['POST'])
@login_required
def ai_analysis():
    """Generate a concise LLM analysis for the current image result."""
    try:
        report_data = request.get_json() or {}
        tampered = bool(report_data.get('tampering_detected'))
        confidence = float(report_data.get('confidence', 0))
        risk_level = report_data.get('risk_level') or calculate_risk_level(tampered, confidence)
        analysis_text = generate_llm_analysis(report_data, tampered, confidence, risk_level)
        return jsonify({'success': True, 'analysis': analysis_text})
    except RuntimeError as exc:
        return jsonify({'success': False, 'error': str(exc)}), 502
    except ValueError as exc:
        app.logger.warning(f'Invalid analysis request: {exc}')
        return jsonify({'success': False, 'error': str(exc)}), 400
    except Exception as exc:
        app.logger.exception('AI analysis generation failed')
        return jsonify({'success': False, 'error': 'Unable to generate AI analysis.'}), 500

@app.route('/download-report', methods=['POST'])
@login_required
def download_report():
    """Generate and download a PDF analysis report."""
    try:
        report_data = request.get_json() or {}
        pdf_buffer = make_report_pdf(report_data)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        return send_file(
            pdf_buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f"tamperdetect_report_{timestamp}.pdf"
        )
    except RuntimeError as exc:
        app.logger.warning(f'Report generation runtime error: {exc}')
        return jsonify({'error': str(exc)}), 502
    except ValueError as exc:
        app.logger.warning(f'Report data validation failed: {exc}')
        return jsonify({'error': str(exc)}), 400
    except FileNotFoundError as exc:
        app.logger.warning(f'Report image file missing: {exc}')
        return jsonify({'error': 'Report image not found.'}), 404
    except Exception as exc:
        app.logger.exception("Report generation failed")
        return jsonify({'error': 'Unable to generate PDF report.'}), 500

@app.route('/api/contact', methods=['POST'])
@login_required
def handle_contact():
    """Handle contact form submission"""
    try:
        data = request.get_json(silent=True) or {}
        name = str(data.get('name', '')).strip()
        email = normalize_email(str(data.get('email', '')))
        subject = str(data.get('subject', '')).strip()
        message = str(data.get('message', '')).strip()
        
        if not is_valid_email(email) or not message:
            return jsonify({'error': 'Valid email and message required'}), 400
        if (
            len(name) > MAX_FIELD_LENGTHS["name"]
            or len(subject) > MAX_FIELD_LENGTHS["subject"]
            or len(message) > MAX_FIELD_LENGTHS["message"]
        ):
            return jsonify({'error': 'Message fields are too long'}), 400
        
        conn = get_db_connection()
        conn.execute(
            "INSERT INTO contact_messages (name, email, subject, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, email, subject, message, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        )
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'message': 'Message saved successfully'}), 200
    
    except Exception:
        app.logger.exception("Contact submission failed")
        return jsonify({'error': 'Unable to send message'}), 500

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(400)
def bad_request(error):
    if request.path.startswith('/api') or request.path in {'/upload', '/download-report'}:
        return jsonify({'error': 'Bad request'}), 400
    return render_template('404.html'), 400

@app.errorhandler(500)
def server_error(error):
    return render_template('500.html'), 500

init_db()

if __name__ == '__main__':
    app.run(
        debug=app.config['DEBUG'],
        host=os.environ.get('FLASK_RUN_HOST', '127.0.0.1'),
        port=int(os.environ.get('FLASK_RUN_PORT', 5001))
    )

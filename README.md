# TamperDetect Flask Application

TamperDetect is a Flask-based Final Year Project for AI-assisted image tampering detection. The application lets authenticated users upload an image, run a SegFormer semantic segmentation model, view suspicious regions as a mask or overlay, and download a PDF analysis report.

## Features

- User registration and login with hashed passwords
- SQLite-backed user account storage
- Protected application pages for authenticated users
- Drag-and-drop image upload workflow
- AI model inference using PyTorch and Hugging Face Transformers
- Error Level Analysis (ELA) preprocessing
- Pixel-level tampering mask generation
- Red overlay visualization for suspicious regions
- Confidence score and suspicious area percentage
- Image metadata extraction
- PDF report download with original image, mask, overlay, and metadata
- Contact form endpoint
- Basic security hardening including CSRF protection, secure upload handling, session cookie settings, and security headers

## Project Structure

```text
flask_app/
|-- app.py                  # Main Flask application, routes, model inference, security helpers
|-- config.py               # Development, production, and testing configuration
|-- requirements.txt        # Python package dependencies
|-- segformer_flask.pth     # Trained model checkpoint
|-- instance/               # SQLite database location
|-- uploads/                # Uploaded and generated image files
|-- static/
|   |-- css/
|   |   |-- style.css       # Homepage, upload workspace, navbar, footer, viewer styling
|   |   `-- pages.css       # Auth, feature, about, contact, and content page styling
|   `-- js/
|       `-- script.js       # Navigation state, smooth scroll, fade-in animations
`-- templates/
    |-- base.html           # Shared layout, navigation, footer
    |-- index.html          # Upload, analysis, result, image viewer workflow
    |-- login.html          # Login form
    |-- register.html       # Registration form
    |-- features.html       # Feature overview
    |-- how-it-works.html   # Detection pipeline explanation
    |-- about.html          # Project background
    |-- contact.html        # Contact form
    |-- 404.html            # Not found page
    `-- 500.html            # Server error page
```

## Environment Setup

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate the virtual environment.

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file from `.env.example` and set a strong secret key:

```env
FLASK_ENV=development
FLASK_APP=app.py
SECRET_KEY=replace-with-a-long-random-secret
```

You can generate a strong key with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

5. Ensure `segformer_flask.pth` exists in the project root.

## Running the Application

Start the Flask app:

```bash
python app.py
```

Open the application:

```text
http://127.0.0.1:5001
```

The app uses port `5001` by default. You can override this with:

```bash
set FLASK_RUN_PORT=5002
```

On macOS/Linux:

```bash
export FLASK_RUN_PORT=5002
```

## Configuration

Main configuration is stored in `config.py`.

Important settings:

- `SECRET_KEY`: required in production
- `MAX_CONTENT_LENGTH`: 10MB upload limit
- `UPLOAD_FOLDER`: upload and generated image storage
- `ALLOWED_EXTENSIONS`: supported image formats
- `DATABASE`: SQLite database path
- `SESSION_COOKIE_HTTPONLY`: enabled
- `SESSION_COOKIE_SAMESITE`: `Lax`
- `SESSION_COOKIE_SECURE`: enabled in production

For production:

```env
FLASK_ENV=production
SECRET_KEY=your-production-secret
```

## Backend Flow

1. App starts and loads configuration.
2. SQLite database is initialized if missing.
3. SegFormer model checkpoint is loaded from `segformer_flask.pth`.
4. User registers or logs in.
5. Authenticated user uploads an image.
6. Backend validates extension, filename, path, size, and actual image content.
7. Image metadata is extracted.
8. ELA image is generated.
9. RGB and ELA tensors are combined into a 6-channel model input.
10. Model predicts suspicious pixel regions.
11. Backend generates mask and overlay images.
12. Frontend displays original image, mask/overlay, result message, and confidence score.
13. User can download a PDF analysis report.

## Routes

| Route | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Main upload and analysis workspace |
| `/features` | GET | Feature overview page |
| `/how-it-works` | GET | Detection process page |
| `/about` | GET | Project background page |
| `/contact` | GET | Contact page |
| `/login` | GET, POST | User login |
| `/register` | GET, POST | User registration |
| `/logout` | POST | User logout |
| `/upload` | POST | Image upload and AI analysis |
| `/uploads/<filename>` | GET | Serves protected uploaded/generated files |
| `/download-report` | POST | Generates PDF report |
| `/api/contact` | POST | Handles contact form submission |

## Security Posture

Implemented controls:

- Password hashing with Werkzeug
- Parameterized SQLite queries
- Login-required decorator for protected pages and APIs
- CSRF token validation for state-changing requests
- POST-only logout
- Basic login attempt throttling
- Session clearing on login and logout
- HTTP-only session cookies
- SameSite session cookie policy
- Secure session cookies in production
- Randomized upload filenames
- Filename sanitization with `secure_filename`
- Upload path validation to prevent path traversal
- File extension allowlist
- 10MB upload size limit
- Pillow image verification before model processing
- Decompression bomb pixel limit
- Protected upload serving route
- Generic server error messages for upload/report/contact failures
- Security headers:
  - `Content-Security-Policy`
  - `X-Content-Type-Options`
  - `X-Frame-Options`
  - `Referrer-Policy`

## Frontend Implementation

The frontend uses Jinja templates, CSS, and vanilla JavaScript.

Main user workflow:

1. User logs in or registers.
2. User lands on the upload workspace.
3. User drags an image into the upload zone or chooses a file.
4. JavaScript sends the file to `/upload` with a CSRF header.
5. Loading state is shown while the backend analyzes the image.
6. Result page shows:
   - Original image
   - Detected mask or overlay
   - Confidence score
   - Result message
7. User can zoom the detected output in a modal viewer.
8. User can download a PDF report.

## Model Notes

The model pipeline uses:

- PyTorch
- TorchVision transforms
- Hugging Face `SegformerForSemanticSegmentation`
- Error Level Analysis preprocessing
- Sigmoid probability map
- Threshold-based mask generation
- Suspicious area ratio for image-level tampering decision

The app expects the checkpoint to include:

- `model_config`
- `model_state_dict`
- `preprocessing.mean`
- `preprocessing.std`

## Current Limitations

- Contact form currently prints messages to the console instead of sending email or saving to a table.
- Analysis history is not stored per user.
- Uploaded/generated files are not automatically cleaned up.
- Login throttling is in-memory and resets when the server restarts.
- `requirements.txt` uses CPU-compatible package names; GPU/CUDA installations may need PyTorch packages from the official PyTorch index.
- The README setup assumes the model checkpoint is already present.

## Recommended Next Improvements

- Add tests for login, registration, upload, CSRF, and report generation.
- Store analysis history in SQLite.
- Add a cleanup task for old uploaded files.
- Add email or database persistence for contact messages.
- Move model loading behind clearer startup error handling.
- Add deployment notes for Waitress, Gunicorn, or another production WSGI server.
- Add admin-only review of submitted analyses if needed.

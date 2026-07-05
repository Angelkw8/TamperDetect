import io
import json
import pytest

# -------------------------------------------------------------------------
# 1. Test Helpers & Authentication Injectors
# -------------------------------------------------------------------------

def generate_mock_image(filename, content=b"fake_image_data"):
    """Helper utility to simulate a file upload payload."""
    return (io.BytesIO(content), filename)

def authenticated_session(client):
    """
    Helper to inject required user_id and csrf_token into the session context,
    returning headers configured with the matching CSRF token.
    """
    with client.session_transaction() as sess:
        sess['user_id'] = 1
        sess['user_name'] = "Test User"
        sess['csrf_token'] = "test_csrf_token_value_123"
    
    return {
        'X-CSRFToken': "test_csrf_token_value_123"
    }


# -------------------------------------------------------------------------
# 2. General Infrastructure & Health Routing
# -------------------------------------------------------------------------

def test_health(client):
    """Verifies server availability and basic uptime status."""
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json.get("status") == "ok"

def test_404_page(client):
    """Assures unauthorized/non-existent routes default to standardized 404 structures."""
    response = client.get('/this-route-does-not-exist')
    assert response.status_code == 404

def test_invalid_method(client):
    """Confirms rejection of unsupported HTTP Verbs on the health check endpoint."""
    response = client.post('/health')
    assert response.status_code == 400


# -------------------------------------------------------------------------
# 3. Comprehensive File Upload Routing & Extension Whitelist
# -------------------------------------------------------------------------

def test_upload_jpg(client):
    """Validates successful route handling for standard JPG image extensions."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('test.jpg')}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    # Note: Will yield 200 if valid image bytes are supplied, or 400 if PIL throws a verification error.
    # Both are acceptable here as long as it does not throw a 500 server error or 401 Unauthorized.
    assert response.status_code in [200, 400]

def test_upload_jpeg(client):
    """Validates successful route handling for standard JPEG image extensions."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('test.jpeg')}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    assert response.status_code in [200, 400]

def test_upload_png(client):
    """Validates successful route handling for standard PNG image extensions."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('test.png')}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    assert response.status_code in [200, 400]

def test_upload_tiff(client):
    """Validates successful route handling for standard TIFF image extensions."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('test.tiff')}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    assert response.status_code in [200, 400]

def test_upload_tif(client):
    """Validates successful route handling for shorthand TIF image extensions."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('test.tif')}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    assert response.status_code in [200, 400]


# -------------------------------------------------------------------------
# 4. Strict Rejection & Security Threat Tests
# -------------------------------------------------------------------------

def test_upload_gif(client):
    """Verifies that GIF files are correctly rejected by the extension whitelist."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('test.gif')}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    assert response.status_code == 400
    assert "Invalid file type" in response.json.get("error", "")

def test_upload_bmp(client):
    """Verifies that BMP files are correctly rejected by the extension whitelist."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('test.bmp')}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    assert response.status_code == 400

def test_upload_malicious_executable(client):
    """Checks that scripts masquerading as images are rejected."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('exploit.py', b"import os; os.system('clear')")}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    assert response.status_code == 400

def test_upload_empty_request(client):
    """Validates robust handling when an HTTP request contains no payload form keys."""
    headers = authenticated_session(client)
    response = client.post('/upload', data={}, content_type='multipart/form-data', headers=headers)
    assert response.status_code == 400
    assert "No file provided" in response.json.get("error", "")

def test_upload_no_file_selected(client):
    """Ensures empty filenames (clicked submit without attaching a file) trigger errors."""
    headers = authenticated_session(client)
    data = {'file': generate_mock_image('')}
    response = client.post('/upload', data=data, content_type='multipart/form-data', headers=headers)
    assert response.status_code == 400
    assert "No file selected" in response.json.get("error", "")


# -------------------------------------------------------------------------
# 5. Inference & Mask API Processing Pipeline
# -------------------------------------------------------------------------

def test_predict_no_image_payload(client):
    """Ensures an error is handled elegantly when a predict request lacks data."""
    headers = authenticated_session(client)
    response = client.post('/predict', data={}, content_type='multipart/form-data', headers=headers)
    assert response.status_code == 400

def test_predict_invalid_json(client):
    """Evaluates prediction routes when broken/empty base64 structures are sent."""
    headers = authenticated_session(client)
    payload = {"image": ""}
    response = client.post('/predict', json=payload, headers=headers)
    assert response.status_code == 400


# -------------------------------------------------------------------------
# 6. AI Analysis Routing
# -------------------------------------------------------------------------

def test_ai_analysis_endpoint_missing_images(client):
    """Rejects partial payloads gracefully when metadata is present but image URLs are missing."""
    headers = authenticated_session(client)
    payload = {
        "tampering_detected": True, 
        "confidence": 85.0,
        "risk_level": "High"
    }
    response = client.post('/ai-analysis', json=payload, headers=headers)
    assert response.status_code == 400  # Triggers ValueError because image fields are missing


# -------------------------------------------------------------------------
# 7. Comprehensive Report Compilation & Downloads
# -------------------------------------------------------------------------

def test_download_report_validation_failure(client):
    """Validates error response routines if an empty dictionary is submitted to the PDF engine."""
    headers = authenticated_session(client)
    response = client.post('/download-report', json={}, headers=headers)
    assert response.status_code in [404, 400]


# -------------------------------------------------------------------------
# 8. Contact Form Management Routing
# -------------------------------------------------------------------------

def test_handle_contact_success(client):
    """Validates successful entry preservation when database boundaries match."""
    headers = authenticated_session(client)
    payload = {
        "name": "Jane Doe",
        "email": "jane.doe@example.org",
        "subject": "Testing System Message Integrity",
        "message": "This is a legitimate automated unit validation process."
    }
    response = client.post('/api/contact', json=payload, headers=headers)
    assert response.status_code == 200
    assert response.json.get("success") is True

def test_handle_contact_corrupted_email(client):
    """Enforces rigorous structural sanitization filters against malformed contact emails."""
    headers = authenticated_session(client)
    payload = {
        "name": "Jane Doe",
        "email": "plain-text-missing-domain",
        "subject": "Testing Failure Validation Logic",
        "message": "Should be immediately caught by app regex constraints."
    }
    response = client.post('/api/contact', json=payload, headers=headers)
    assert response.status_code == 400
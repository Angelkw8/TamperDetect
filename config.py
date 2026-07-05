# Flask app configuration
import os
import secrets
from datetime import timedelta

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, 'instance')

class Config:
    """Base configuration"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or secrets.token_urlsafe(32)
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10MB max file size
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER') or os.path.join(BASE_DIR, 'uploads')
    ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'tif', 'tiff'}
    # Use DATABASE (not DATABASE_URL) — Render sets DATABASE_URL for Postgres automatically.
    DATABASE = os.environ.get('DATABASE') or os.path.join(INSTANCE_DIR, 'tamperdetect.db')
    MODEL_PATH = os.environ.get('MODEL_PATH') or os.path.join(BASE_DIR, 'segformer_flask.pth')

    # Session configuration
    PERMANENT_SESSION_LIFETIME = timedelta(days=7)
    # WARNING: SESSION_COOKIE_SECURE=True REQUIRES HTTPS or all sessions will fail silently
    SESSION_COOKIE_SECURE = False  # Set to True ONLY when running behind HTTPS proxy
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    SESSION_COOKIE_NAME = 'tamperdetect_session'

class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    TESTING = False

class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    TESTING = False
    SESSION_COOKIE_SECURE = True
    SECRET_KEY = os.environ.get('SECRET_KEY')

class TestingConfig(Config):
    """Testing configuration"""
    DEBUG = True
    TESTING = True
    WTF_CSRF_ENABLED = False

config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}

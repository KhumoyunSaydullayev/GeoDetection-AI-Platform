"""
project/settings.py — Updated with django-allauth + Custom User + Google OAuth
"""
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent

MEDIA_URL = '/media/'
MEDIA_ROOT = os.path.join(BASE_DIR, 'media')

SECRET_KEY = 'django-insecure-dynu&0y#n^smj6pv^nz9sbi3r=tno_nrfnehj@co)3q!mz)+#b'

DEBUG = True
ALLOWED_HOSTS = ['*']

# ============================================================
# INSTALLED APPS
# ============================================================
INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'django.contrib.sites',          # allauth requires sites

    # ---- allauth ----
    'allauth',
    'allauth.account',
    'allauth.socialaccount',
    'allauth.socialaccount.providers.google',

    # ---- app ----
    'geodetection',
]

# ============================================================
# MIDDLEWARE
# ============================================================
MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',

    # allauth middleware (required since v0.56+)
    'allauth.account.middleware.AccountMiddleware',
]

ROOT_URLCONF = 'project.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': ['template'],   # <-- "templates" (standard Django convention)
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.request',   # allauth needs this
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'project.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'Asia/Tashkent'
USE_I18N = True
USE_TZ = True

STATIC_URL = 'static/'
STATICFILES_DIRS = [BASE_DIR / "static"]

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# DATA_UPLOAD_MAX_MEMORY_SIZE — katta TIF fayllar uchun (100MB)
DATA_UPLOAD_MAX_MEMORY_SIZE = 104857600
FILE_UPLOAD_MAX_MEMORY_SIZE = 104857600

# ============================================================
# CUSTOM USER MODEL
# ============================================================
AUTH_USER_MODEL = 'geodetection.CustomUser'

# ============================================================
# DJANGO SITES
# ============================================================
SITE_ID = 1

# ============================================================
# DJANGO-ALLAUTH CONFIGURATION
# ============================================================
AUTHENTICATION_BACKENDS = [
    'django.contrib.auth.backends.ModelBackend',
    'allauth.account.auth_backends.AuthenticationBackend',
]

# --- Email-based login (no username required) ---
ACCOUNT_AUTHENTICATION_METHOD = 'username_email'
ACCOUNT_USERNAME_REQUIRED = False
ACCOUNT_EMAIL_REQUIRED = True
ACCOUNT_UNIQUE_EMAIL = True
ACCOUNT_EMAIL_VERIFICATION = 'none'   # Users must verify email
ACCOUNT_LOGIN_ON_EMAIL_CONFIRMATION = True
ACCOUNT_SIGNUP_PASSWORD_ENTER_TWICE = True
ACCOUNT_SESSION_REMEMBER = True
ACCOUNT_LOGOUT_ON_GET = False               # Show confirmation page

# --- Custom adapter ---
ACCOUNT_ADAPTER = 'geodetection.adapters.CustomAccountAdapter'
SOCIALACCOUNT_ADAPTER = 'geodetection.adapters.CustomSocialAccountAdapter'

# --- Social account ---
SOCIALACCOUNT_AUTO_SIGNUP = True
SOCIALACCOUNT_EMAIL_AUTHENTICATION_AUTO_CONNECT = True
SOCIALACCOUNT_LOGIN_ON_GET = True

# --- Google OAuth: email auto-verified, skip email verification ---
SOCIALACCOUNT_EMAIL_VERIFICATION = 'none'
SOCIALACCOUNT_STORE_TOKENS = True

# --- Redirects ---
LOGIN_REDIRECT_URL = '/'
ACCOUNT_LOGOUT_REDIRECT_URL = '/'
LOGIN_URL = '/accounts/login/'

# --- Google OAuth Provider ---
SOCIALACCOUNT_PROVIDERS = {
    'google': {
        'SCOPE': ['profile', 'email'],
        'AUTH_PARAMS': {'access_type': 'online'},
        'APP': {
            'client_id': os.environ.get('GOOGLE_CLIENT_ID', 'your-google-client-id-here'),
            'secret': os.environ.get('GOOGLE_CLIENT_SECRET', 'your-google-client-secret-here'),
        },
        'VERIFIED_EMAIL': True,
    }
}

# ============================================================
# EMAIL BACKEND — Gmail SMTP
# ============================================================
# Gmail orqali haqiqiy email yuborish uchun:
# 1. Google Account → Security → 2-Step Verification yoqing
# 2. App passwords → "Mail" tanlang → parol oling
# 3. Olingan 16 belgili parolni EMAIL_HOST_PASSWORD ga qo'ying
#
# Hozircha console backend — terminalda ko'rinadi:
# EMAIL_BACKEND = 'django.core.mail.backends.console.EmailBackend'
#
# Gmail SMTP orqali haqiqiy yuborish:
EMAIL_BACKEND = 'django.core.mail.backends.smtp.EmailBackend'
EMAIL_HOST = 'smtp.gmail.com'
EMAIL_PORT = 587
EMAIL_USE_TLS = True
EMAIL_HOST_USER = 'humoyunsaydullayev7@gmail.com'      # Sizning Gmail manzilingiz
EMAIL_HOST_PASSWORD = ''                                 # <-- BU YERGA APP PASSWORD QOYING!
DEFAULT_FROM_EMAIL = 'GeoDetection <humoyunsaydullayev7@gmail.com>'

# Agar APP PASSWORD yo'q bo'lsa, console ga qaytaring:
# EMAIL_BACKEND = 'django.core.mail.backends.console.EmailBackend'

# ============================================================
# SECURITY (uncomment for production)
# ============================================================
# SECURE_BROWSER_XSS_FILTER = True
# SECURE_CONTENT_TYPE_NOSNIFF = True
# SESSION_COOKIE_SECURE = True
# CSRF_COOKIE_SECURE = True
# SECURE_SSL_REDIRECT = True
CSRF_TRUSTED_ORIGINS = [
    'http://localhost:8000',
    'http://127.0.0.1:8000',
]

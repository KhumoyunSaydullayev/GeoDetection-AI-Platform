"""
project/urls.py — Updated with allauth + profile + premium + admin dashboard
"""
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from geodetection import views

urlpatterns = [
    # ---- allauth ----
    path('accounts/', include('allauth.urls')),

    # ---- main pages ----
    path('', views.index, name='index'),
    path('dataset/', views.dataset_view, name='dataset'),
    path('model/', views.model_view, name='model'),
    path('analysis/', views.analysis, name='analysis'),

    # ---- user profile & premium ----
    path('profile/', views.profile_view, name='profile'),
    path('topup/', views.topup_balance, name='topup_balance'),
    path('buy-premium/', views.buy_premium, name='buy_premium'),

    # ---- admin (custom) ----
    path('admin/login/', views.admin_login, name='admin_login'),
    path('admin/', views.admin_dashboard, name='admin_dashboard'),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

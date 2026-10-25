"""
geodetection/admin.py
"""
from django.contrib import admin
from django.contrib.auth.admin import UserAdmin
from .models import CustomUser, AnalysisHistory, BalanceTopUp
from .forms import CustomUserCreationForm, CustomUserChangeForm


@admin.register(CustomUser)
class CustomUserAdmin(UserAdmin):
    add_form = CustomUserCreationForm
    form = CustomUserChangeForm
    model = CustomUser
    list_display = ('email', 'username', 'is_premium', 'balance', 'daily_analyses_count', 'is_staff')
    list_filter = ('is_premium', 'is_staff', 'is_active')
    fieldsets = UserAdmin.fieldsets + (
        ('Premium & Balance', {
            'fields': ('is_premium', 'premium_until', 'balance',
                       'daily_analyses_count', 'last_analysis_date', 'avatar_url'),
        }),
    )
    add_fieldsets = UserAdmin.add_fieldsets + (
        (None, {'fields': ('email',)}),
    )
    search_fields = ('email', 'username')
    ordering = ('email',)


@admin.register(AnalysisHistory)
class AnalysisHistoryAdmin(admin.ModelAdmin):
    list_display = ('user', 'created_at', 'change_pct', 'urban_delta')
    list_filter = ('created_at',)
    search_fields = ('user__email',)


@admin.register(BalanceTopUp)
class BalanceTopUpAdmin(admin.ModelAdmin):
    list_display = ('user', 'amount', 'created_at', 'note')

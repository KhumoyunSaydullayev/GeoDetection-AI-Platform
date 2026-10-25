"""
geodetection/models.py — Custom User + Premium Subscription + Analysis History
"""
from django.contrib.auth.models import AbstractUser
from django.db import models
from django.utils import timezone


class CustomUser(AbstractUser):
    """
    Custom User model with premium subscription fields.
    Login by email (username is auto-generated).
    """
    # ---- Premium subscription ----
    is_premium = models.BooleanField(default=False, verbose_name="Premium foydalanuvchi")
    premium_until = models.DateTimeField(null=True, blank=True, verbose_name="Premium muddati")
    
    # ---- Balance (UZS) ----
    balance = models.PositiveIntegerField(default=0, verbose_name="Balans (so'm)")
    
    # ---- Daily analysis limit (free = 2/day) ----
    daily_analyses_count = models.PositiveIntegerField(default=0)
    last_analysis_date = models.DateField(null=True, blank=True)
    
    # ---- Profile extras ----
    avatar_url = models.URLField(blank=True, default="")
    
    class Meta:
        verbose_name = "Foydalanuvchi"
        verbose_name_plural = "Foydalanuvchilar"
    
    def __str__(self):
        return self.email or self.username
    
    # ---- Helpers ----
    @property
    def premium_active(self):
        """Check if premium is currently active."""
        if not self.is_premium:
            return False
        if self.premium_until and self.premium_until < timezone.now():
            # Expired — deactivate
            self.is_premium = False
            self.save(update_fields=['is_premium'])
            return False
        return True
    
    @property
    def premium_days_left(self):
        """Days remaining on premium subscription."""
        if not self.premium_active:
            return 0
        if self.premium_until:
            delta = self.premium_until - timezone.now()
            return max(0, delta.days)
        return 0
    
    def can_run_analysis(self):
        """
        Check if user can run analysis right now.
        Premium = unlimited. Free = 2/day.
        Returns (allowed: bool, reason: str)
        """
        if self.premium_active:
            return True, ""
        
        today = timezone.now().date()
        if self.last_analysis_date != today:
            # New day — reset counter
            self.daily_analyses_count = 0
            self.last_analysis_date = today
            self.save(update_fields=['daily_analyses_count', 'last_analysis_date'])
        
        if self.daily_analyses_count >= 2:
            return False, "Kunlik 2 ta bepul tahlil limitiga yetdingiz. Premium ga o'ting!"
        
        return True, ""
    
    def increment_analysis_count(self):
        """Increment daily analysis counter after successful run."""
        today = timezone.now().date()
        if self.last_analysis_date != today:
            self.daily_analyses_count = 1
            self.last_analysis_date = today
        else:
            self.daily_analyses_count += 1
        self.save(update_fields=['daily_analyses_count', 'last_analysis_date'])
    
    def activate_premium(self, days):
        """Activate premium for given number of days."""
        now = timezone.now()
        if self.premium_active and self.premium_until:
            # Extend from current expiry
            self.premium_until = self.premium_until + timezone.timedelta(days=days)
        else:
            self.premium_until = now + timezone.timedelta(days=days)
        self.is_premium = True
        self.save(update_fields=['is_premium', 'premium_until'])


class AnalysisHistory(models.Model):
    """Stores each analysis run for the user profile page."""
    user = models.ForeignKey(
        CustomUser, on_delete=models.CASCADE, related_name='analyses'
    )
    created_at = models.DateTimeField(auto_now_add=True)
    session_id = models.CharField(max_length=20)
    change_pct = models.FloatField(default=0, verbose_name="O'zgarish %")
    urban_delta = models.FloatField(default=0)
    conclusion = models.TextField(blank=True, default="")
    zip_url = models.CharField(max_length=500, blank=True, default="")
    
    class Meta:
        ordering = ['-created_at']
        verbose_name = "Tahlil tarixi"
        verbose_name_plural = "Tahlil tarixi"
    
    def __str__(self):
        return f"{self.user} — {self.created_at:%Y-%m-%d %H:%M}"


class BalanceTopUp(models.Model):
    """Log of balance top-ups (for auditing / future payment integration)."""
    user = models.ForeignKey(
        CustomUser, on_delete=models.CASCADE, related_name='topups'
    )
    amount = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)
    note = models.CharField(max_length=255, blank=True, default="Simulyatsiya")
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.user} +{self.amount} so'm"

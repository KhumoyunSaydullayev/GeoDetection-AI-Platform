"""
geodetection/adapters.py — Custom allauth adapter
"""
import uuid
from allauth.account.adapter import DefaultAccountAdapter
from allauth.socialaccount.adapter import DefaultSocialAccountAdapter


class CustomAccountAdapter(DefaultAccountAdapter):
    """
    - Auto-generates a username so users only need email + password.
    - Populates avatar_url from social if available.
    """
    def save_user(self, request, user, form, commit=True):
        user = super().save_user(request, user, form, commit=False)
        if not user.username:
            # Generate a unique username from email prefix
            prefix = user.email.split('@')[0] if user.email else 'user'
            user.username = f"{prefix}_{uuid.uuid4().hex[:6]}"
        if commit:
            user.save()
        return user


class CustomSocialAccountAdapter(DefaultSocialAccountAdapter):
    """Pull avatar from Google profile and handle auto-connect."""

    def is_auto_signup_allowed(self, request, sociallogin):
        """Allow auto signup for social accounts (Google)."""
        return True

    def save_user(self, request, sociallogin, form=None):
        user = super().save_user(request, sociallogin, form)
        data = sociallogin.account.extra_data
        if not user.avatar_url:
            user.avatar_url = data.get('picture', '')
            user.save(update_fields=['avatar_url'])
        return user

    def pre_social_login(self, request, sociallogin):
        """
        If a user with this email already exists, connect the social account.
        This prevents "email already exists" errors for Google login.
        """
        from allauth.account.models import EmailAddress
        from django.contrib.auth import get_user_model

        User = get_user_model()

        # If social login already has a user, do nothing
        if sociallogin.is_existing:
            return

        # Check if email exists
        email = sociallogin.account.extra_data.get('email', '').lower()
        if not email:
            return

        try:
            existing_user = User.objects.get(email__iexact=email)
            # Connect the social account to the existing user
            sociallogin.connect(request, existing_user)
        except User.DoesNotExist:
            pass

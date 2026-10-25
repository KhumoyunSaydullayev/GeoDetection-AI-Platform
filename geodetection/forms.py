"""
geodetection/forms.py — Custom forms
"""
from django import forms
from django.contrib.auth.forms import UserCreationForm, UserChangeForm
from .models import CustomUser


class CustomUserCreationForm(UserCreationForm):
    """Used by allauth & admin."""
    class Meta:
        model = CustomUser
        fields = ('email',)


class CustomUserChangeForm(UserChangeForm):
    class Meta:
        model = CustomUser
        fields = ('email',)


class TopUpForm(forms.Form):
    """Balance top-up simulation form."""
    AMOUNT_CHOICES = [
        (10000,  "10 000 so'm"),
        (25000,  "25 000 so'm"),
        (50000,  "50 000 so'm"),
        (100000, "100 000 so'm"),
    ]
    amount = forms.TypedChoiceField(
        choices=AMOUNT_CHOICES,
        coerce=int,
        label="Miqdor",
    )

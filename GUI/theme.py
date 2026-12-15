"""Application-wide visual themes for the NiceGUI shell and plotter chrome."""

from __future__ import annotations

import re

THEMES = {
    "Dark": {"bg": "#09090b", "surface": "#18181b", "surface2": "#27272a", "border": "#3f3f46", "text": "#f4f4f5", "muted": "#a1a1aa", "accent": "#f87171"},
    "Light": {"bg": "#f1f5f9", "surface": "#ffffff", "surface2": "#e2e8f0", "border": "#cbd5e1", "text": "#0f172a", "muted": "#475569", "accent": "#dc2626"},
    "Ocean Blue": {"bg": "#071827", "surface": "#0d263a", "surface2": "#153b55", "border": "#28536d", "text": "#e6f6ff", "muted": "#9bbdd0", "accent": "#38bdf8"},
    "Violet": {"bg": "#160f24", "surface": "#241832", "surface2": "#38254d", "border": "#59406f", "text": "#f5edff", "muted": "#c2add8", "accent": "#c084fc"},
    "Forest Green": {"bg": "#0b1711", "surface": "#14251a", "surface2": "#203a29", "border": "#365642", "text": "#eef8ef", "muted": "#a9c4ae", "accent": "#4ade80"},
    "Sunset": {"bg": "#21120f", "surface": "#321b16", "surface2": "#4c2820", "border": "#754438", "text": "#fff3e9", "muted": "#d8b4a6", "accent": "#fb923c"},
    "Ombre": {"bg": "#111827", "bg_gradient": "linear-gradient(135deg, #111827 0%, #312e81 48%, #701a75 100%)", "surface": "#1e1b3a", "surface2": "#30264f", "border": "#51416f", "text": "#f5f3ff", "muted": "#c4b5fd", "accent": "#e879f9"},
}

THEME_COLORS = {
    "bg": "Background",
    "surface": "Panels",
    "surface2": "Input surfaces",
    "border": "Borders",
    "text": "Text",
    "muted": "Secondary text",
    "accent": "Accent",
}

def validate_custom_theme(name: str, palette: dict) -> dict[str, str]:
    """Validate the structured values before using them in CSS."""
    if not isinstance(name, str) or not name.strip() or len(name) > 48:
        raise ValueError("Enter a theme name between 1 and 48 characters.")
    if name.casefold() in {builtin.casefold() for builtin in THEMES}:
        raise ValueError("Choose a name different from the built-in themes.")
    return validate_theme_palette(palette)


def validate_theme_palette(palette: dict) -> dict[str, str]:
    """Normalize a custom palette's editor values."""
    if not isinstance(palette, dict) or palette.get("scheme") not in ("light", "dark"):
        raise ValueError("Choose a light or dark color scheme.")
    colors = {}
    for key, label in THEME_COLORS.items():
        color = palette.get(key)
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError(f"{label} must be a six-digit hex color, such as #336699.")
        colors[key] = color.lower()
    return {**colors, "scheme": palette["scheme"]}


def read_custom_themes(themes: dict) -> dict[str, dict[str, str]]:
    """Keep valid palettes when reading a presets file or backup."""
    valid = {}
    for name, palette in themes.items():
        try:
            valid[name] = validate_custom_theme(name, palette)
        except ValueError:
            continue
    return valid


def normalize_theme(name: str | None, custom_themes: dict | None = None) -> str:
    """Return a supported theme name, falling back to Dark for unknown values."""
    return name if isinstance(name, str) and (name in THEMES or name in (custom_themes or {})) else "Dark"


def theme_scheme(name: str | None, custom_themes: dict | None = None) -> str:
    """Return the light/dark mode used by native controls and plot dialogs."""
    if name == "Light":
        return "light"
    return (custom_themes or {}).get(normalize_theme(name, custom_themes), {}).get("scheme", "dark")


def theme_css(name: str | None, custom_themes: dict | None = None) -> str:
    """Build theme overrides for application controls while leaving plotted data untouched."""
    selected = normalize_theme(name, custom_themes)
    t = THEMES[selected] if selected in THEMES else (custom_themes or {})[selected]
    return f"""
      :root {{ --mp-bg: {t['bg']}; --mp-bg-gradient: {t.get('bg_gradient', t['bg'])}; --mp-surface: {t['surface']}; --mp-surface-2: {t['surface2']}; --mp-border: {t['border']}; --mp-text: {t['text']}; --mp-muted: {t['muted']}; --mp-accent: {t['accent']}; color-scheme: {theme_scheme(selected, custom_themes)}; }}
      html, body, .q-page {{ background: var(--mp-canvas-bg, var(--mp-bg-gradient)) !important; color: var(--mp-text) !important; }}
      .q-card, .q-dialog .q-card, .q-menu, .q-tooltip {{ background: var(--mp-surface) !important; color: var(--mp-text) !important; border-color: var(--mp-border) !important; }}
      .q-btn.mp-theme-preview {{ background: var(--mp-preview-surface) !important; color: var(--mp-preview-text) !important; border-color: var(--mp-preview-border) !important; text-align: left; }}
      .mp-theme-preview .q-btn__content {{ width: 100%; }}
      .q-btn.mp-theme-selected {{ outline: 2px solid var(--mp-accent); outline-offset: 2px; }}
      .q-field__control, .q-field--outlined .q-field__control:before {{ border-color: var(--mp-border) !important; }}
      .q-field__control, .q-field__native, .q-field__input, .q-field__label, .q-checkbox__label, .q-radio__label, .q-toggle__label, .q-tab, .q-item {{ color: var(--mp-text) !important; }}
      .q-field__control {{ background: color-mix(in srgb, var(--mp-surface-2) 58%, transparent) !important; }}
      .q-tab-panels, .q-tab-panel {{ background: transparent !important; color: var(--mp-text) !important; }}
      .q-tab--active, .q-tabs__indicator {{ color: var(--mp-accent) !important; }}
      .mp-navbar {{ background: color-mix(in srgb, var(--mp-surface) 96%, transparent) !important; border-color: var(--mp-border) !important; color: var(--mp-text) !important; }}
      .mp-nav-link {{ color: var(--mp-muted) !important; }}
      .mp-nav-link[style*="color: #f87171"] {{ color: var(--mp-accent) !important; background: color-mix(in srgb, var(--mp-accent) 16%, transparent) !important; border-color: color-mix(in srgb, var(--mp-accent) 42%, transparent) !important; }}
      .mp-nav-link:hover {{ background: color-mix(in srgb, var(--mp-accent) 16%, transparent) !important; color: var(--mp-text) !important; }}
      [style*="color: #f8fafc"], [style*="color: #f3f4f6"], [style*="color: #e2e8f0"], [style*="color: #cbd5e1"], [style*="color: #94a3b8"], [style*="color: #71717a"] {{ color: var(--mp-text) !important; }}
      [style*="background: #18181b"], [style*="background-color: #18181b"], [style*="background: #1f1f23"], [style*="background-color: #1f1f23"], [style*="background: #27272a"], [style*="background-color: #27272a"], [style*="background: #0b1120"], [style*="background-color: #0b1120"], [style*="background: #0f172a"], [style*="background-color: #0f172a"], [style*="background: #1e293b"], [style*="background-color: #1e293b"], [style*="background: #334155"], [style*="background-color: #334155"], [style*="background: #060b16"], [style*="background-color: #060b16"] {{ background: var(--mp-surface) !important; border-color: var(--mp-border) !important; }}
      #map {{ background: var(--mp-bg-gradient) !important; }}
      #title-hud, #hover-hud, #colorbar-hud, #hint-hud, #panel-grid-overlay, #panel-grid-header, .plot-theme-panel {{ background: var(--mp-surface) !important; color: var(--mp-text) !important; border-color: var(--mp-border) !important; }}
      #title-hud .time-sub, #colorbar-title, #colorbar-ticks {{ color: var(--mp-muted) !important; }}
      #panel-grid-title {{ color: var(--mp-text) !important; }}
    """

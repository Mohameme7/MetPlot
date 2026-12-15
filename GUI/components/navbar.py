"""Global top navigation bar with active-route indicators."""

from __future__ import annotations

import json

from nicegui import ui

from state import preset_store
from theme import normalize_theme, theme_css


NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("Home", "/", "home"),
    ("Download", "/download", "cloud_download"),
    ("Process", "/process", "auto_fix_high"),
    ("Plot", "/plot", "public"),
    ("Verify", "/verify", "fact_check"),
    ("Colormaps", "/colormaptest", "palette"),
    ("Settings", "/settings", "settings"),
)


def _detect_current_path(active_path: str | None) -> str:
    """Resolve the active route path either from the explicit argument or NiceGUI client context."""
    if active_path is not None:
        return active_path
    try:
        page_obj = getattr(ui.context.client, "page", None)
        return str(getattr(page_obj, "path", "") or "")
    except Exception:
        return ""


def global_navbar(active_path: str | None = None) -> None:
    """Render the fixed navigation bar and apply the saved application theme."""
    custom = preset_store.custom_themes
    theme = normalize_theme(preset_store.get_setting("theme"), custom)
    css = theme_css(theme, custom)
    theme_json = json.dumps(theme).replace("<", "\\u003c")
    current_path = _detect_current_path(active_path)

    ui.add_head_html(
        f"""
        <style id="metplot-theme-style">{css}</style>
        <script>
          window.__metplotSetTheme = function(themeName, cssText) {{
            let style = document.getElementById('metplot-theme-style');
            if (!style) {{ style = document.createElement('style'); style.id = 'metplot-theme-style'; document.head.appendChild(style); }}
            style.textContent = cssText;
            document.documentElement.dataset.metplotTheme = themeName;
            document.querySelectorAll('iframe').forEach(frame => {{
              try {{ frame.contentWindow.postMessage({{type: 'metplot-theme', theme: themeName, css: cssText}}, '*'); }} catch (_) {{}}
            }});
          }};
          window.__metplotSetTheme({theme_json}, {json.dumps(css)});
        </script>
        <style>
          .mp-nav-link {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 12px;
            border-radius: 8px;
            text-decoration: none;
            font-size: 13px;
            font-weight: 600;
            letter-spacing: 0.3px;
            transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease;
          }}
          .mp-nav-link:hover {{
            background: rgba(255, 255, 255, 0.08);
            color: #ffffff !important;
          }}
        </style>
        """
    )

    with ui.row().classes("mp-navbar").style(
        "background: rgba(20, 20, 24, 0.96); backdrop-filter: blur(8px); color: white; "
        "display: flex; justify-content: space-between; align-items: center; "
        "padding: 0 22px; position: fixed; top: 0; left: 0; right: 0; "
        "z-index: 1000; border-bottom: 1px solid #27272a; "
        "box-shadow: 0 2px 10px rgba(0, 0, 0, 0.28); height: 56px; flex-wrap: nowrap;"
    ):
        with ui.link(target="/").style("text-decoration: none; display: inline-flex; align-items: center; gap: 8px;"):
            with ui.row().style(
                "align-items: center; gap: 7px; "
                "background: linear-gradient(135deg, #ef4444, #dc2626); "
                "color: white; padding: 6px 15px; border-radius: 8px; "
                "box-shadow: 0 2px 8px rgba(239, 68, 68, 0.3);"
            ):
                ui.icon("thunderstorm", size="18px")
                ui.label("MetPlot").style(
                    "font-weight: 800; text-transform: uppercase; letter-spacing: 1.5px; font-size: 15px;"
                )

        with ui.row().style("display: flex; gap: 6px; align-items: center; flex-wrap: nowrap;"):
            for label, route, icon_name in NAV_ITEMS:
                is_active = current_path == route
                if is_active:
                    st = (
                        "color: #f87171; background: rgba(239, 68, 68, 0.15); "
                        "border: 1px solid rgba(239, 68, 68, 0.4); font-weight: 700;"
                    )
                else:
                    st = "color: #cbd5e1; background: transparent; border: 1px solid transparent;"
                with ui.link(target=route).classes("mp-nav-link").style(st):
                    ui.icon(icon_name, size="16px")
                    ui.label(label)

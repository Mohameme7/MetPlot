"""Application palette selection and editing in Settings."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from nicegui import run, ui

from presets_and_formulas import PresetStore
from theme import THEME_COLORS, THEMES, normalize_theme, theme_css, theme_scheme, validate_theme_palette


def build_theme_panel(store: PresetStore) -> Callable[[], Awaitable[None]]:
    """Build the Themes tab and return its refresh action for preset imports."""
    def active_theme() -> str:
        return normalize_theme(store.get_setting("theme"), store.custom_themes)

    async def refresh() -> None:
        selected = active_theme()
        css = theme_css(selected, store.custom_themes)
        render_themes.refresh()
        await ui.run_javascript(f"window.__metplotSetTheme({json.dumps(selected)}, {json.dumps(css)})")

    async def select_theme(name: str) -> None:
        if name == active_theme():
            return
        await run.io_bound(store.set_setting, "theme", name)
        await refresh()
        ui.notify(f"{name} theme applied.", type="positive")

    async def delete_theme(name: str) -> None:
        with ui.dialog() as dialog, ui.card().classes("w-96 max-w-full"):
            ui.label(f'Delete the custom theme "{name}"?').classes("font-bold")
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=lambda: dialog.submit(False))
                ui.button("Delete", color="negative", on_click=lambda: dialog.submit(True))
        confirmed = await dialog
        dialog.delete()
        if confirmed:
            await run.io_bound(store.delete_custom_theme, name)
            await refresh()
            ui.notify(f"Deleted theme '{name}'.", type="positive")

    def open_editor(original: str | None = None) -> None:
        palettes = {**THEMES, **store.custom_themes}
        base = original or active_theme()
        palette = palettes[base]

        with ui.dialog() as dialog, ui.card().classes("w-[640px] max-w-[95vw]"):
            ui.label("Edit theme" if original else "Theme Maker").classes("text-lg font-bold")
            name = ui.input("Theme name", value=original or "").props("dense outlined maxlength=48").classes("w-full")
            with ui.row().classes("w-full items-center"):
                if original is None:
                    ui.select(
                        list(palettes), value=base, label="Start from", on_change=lambda e: load_palette(e.value),
                    ).props("dense outlined").classes("flex-1")
                scheme = ui.select(
                    {"dark": "Dark", "light": "Light"}, label="Color scheme",
                    value=theme_scheme(base, store.custom_themes),
                    on_change=lambda: update_preview(),
                ).props("dense outlined").classes("flex-1")
            with ui.element("div").classes("grid grid-cols-1 sm:grid-cols-2 gap-2 w-full"):
                colors = {
                    key: ui.color_input(
                        label, value=palette[key], preview=True, on_change=lambda: update_preview(),
                    ).props("dense outlined").classes("w-full")
                    for key, label in THEME_COLORS.items()
                }
            preview = ui.column().classes("w-full rounded-lg p-3")
            with preview:
                with ui.column().classes("w-full rounded-md border p-3 gap-2").style(
                    "background: var(--sample-surface); border-color: var(--sample-border);"
                ):
                    ui.label("Theme preview").classes("font-bold")
                    ui.label("Secondary text on a panel").style("color: var(--sample-muted);")
                    ui.label("Input surface").classes("rounded border px-2 py-1").style(
                        "background: var(--sample-surface2); border-color: var(--sample-border);"
                    )
                    ui.label("Accent color").classes("font-semibold").style("color: var(--sample-accent);")
            error = ui.label().classes("text-negative")
            error.set_visibility(False)

            def palette_values() -> dict:
                return {
                    **{key: (field.value or "").strip() for key, field in colors.items()},
                    "scheme": scheme.value,
                }

            def update_preview() -> None:
                try:
                    cleaned = validate_theme_palette(palette_values())
                except ValueError as exc:
                    error.set_text(str(exc))
                    error.set_visibility(True)
                    return
                variables = " ".join(f"--sample-{key}: {cleaned[key]};" for key in THEME_COLORS)
                preview.style(replace=f"{variables} background: var(--sample-bg); color: var(--sample-text);")
                error.set_visibility(False)

            def load_palette(selected: str) -> None:
                for key, field in colors.items():
                    field.set_value(palettes[selected][key])
                scheme.set_value(theme_scheme(selected, store.custom_themes))
                update_preview()

            async def save() -> None:
                save_button.disable()
                try:
                    selected = await run.io_bound(store.save_custom_theme, name.value or "", palette_values(), original)
                except (ValueError, OSError) as exc:
                    error.set_text(str(exc))
                    error.set_visibility(True)
                    return
                finally:
                    save_button.enable()
                dialog.close()
                await refresh()
                ui.notify(f"Saved and applied '{selected}'.", type="positive")

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
                save_button = ui.button("Save & Apply", icon="save", on_click=save).props("no-caps")
            update_preview()
        dialog.on("hide", dialog.delete)
        dialog.open()

    @ui.refreshable
    def render_themes() -> None:
        selected = active_theme()
        ui.label("Built-in themes").classes("font-semibold")
        with ui.row().classes("w-full gap-3"):
            for name, palette in THEMES.items():
                theme_tile(name, palette, selected)
        ui.label("Custom themes").classes("font-semibold mt-3")
        if not store.custom_themes:
            ui.label("Create a theme to save your own palette.").style("color: var(--mp-muted);")
        with ui.row().classes("w-full gap-3"):
            for name, palette in store.custom_themes.items():
                with ui.column().classes("gap-0"):
                    theme_tile(name, palette, selected)
                    with ui.row().classes("w-full justify-end gap-0"):
                        ui.button(icon="edit", on_click=lambda n=name: open_editor(n)).mark(f"edit-theme:{name}").props(
                            "flat round dense aria-label=Edit"
                        ).tooltip(f"Edit {name}")
                        ui.button(icon="delete", on_click=lambda n=name: delete_theme(n)).mark(f"delete-theme:{name}").props(
                            "flat round dense aria-label=Delete"
                        ).tooltip(f"Delete {name}")

    def theme_tile(name: str, palette: dict[str, str], selected: str) -> None:
        classes = "mp-theme-preview mp-theme-selected" if name == selected else "mp-theme-preview"
        with ui.button(on_click=lambda: select_theme(name)).mark(f"theme:{name}").props("unelevated no-caps").classes(classes).style(
            f"--mp-preview-surface: {palette['surface']}; --mp-preview-text: {palette['text']}; "
            f"--mp-preview-border: {palette['border']}; width: 160px; min-height: 72px; padding: 12px; "
            "border-radius: 10px; border: 1px solid var(--mp-preview-border);"
        ):
            with ui.column().classes("w-full gap-2"):
                with ui.row().classes("w-full items-center justify-between no-wrap"):
                    ui.label(name).classes("break-all text-sm font-semibold")
                    if name == selected:
                        ui.icon("check_circle", size="18px").style(f"color: {palette['accent']};")
                ui.element("div").classes("w-full rounded-full").style(
                    f"height: 8px; background: linear-gradient(90deg, {palette['bg']}, {palette['accent']});"
                )

    with ui.row().classes("w-full items-center justify-between"):
        ui.label("Application theme").classes("text-lg font-bold")
        ui.button("+ New Theme", icon="palette", on_click=lambda: open_editor()).props("no-caps")
    ui.label("Choose a palette to apply it, or create your own.").style("color: var(--mp-muted);")
    render_themes()
    return refresh

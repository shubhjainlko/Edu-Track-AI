# Edu Track AI — UI Design System Guide

## 1. Brand Identity ("Verdant Scholar")
Edu Track AI uses a calm, accessible academic palette designed for institutional clarity:
- **Primary Brand (`--edu-brand`)**: Deep Botanical Teal `#0F5C54` (Light) / `#2DD4BF` (Dark)
- **Editorial Accent (`--edu-accent`)**: Warm Terracotta `#C2593F` (Light) / `#FB923C` (Dark)
- **Typography**: `Plus Jakarta Sans` (headings) + `Inter` (body, tables, controls)
- **Spacing Scale**: `4 / 8 / 12 / 16 / 24 / 32 px` defined in `ui/theme.py` (`SPACING_SCALE`)
- **Risk Semantics (Icon + Color)**:
  - `Low Risk`: `●` `#15803D` (Light) / `#4ADE80` (Dark)
  - `Medium Risk`: `◆` `#B45309` (Light) / `#FBBF24` (Dark)
  - `High Risk`: `▲` `#B91C1C` (Light) / `#F87171` (Dark)

## 2. File Organization
- `ui/theme.py` — Light/Dark token dictionaries, `brand_logo_svg()`, `inject_design_system()`, and `style_plotly_chart()`.
- `ui/styles.css` — Central CSS rules using `var(--edu-*)` tokens, responsive breakpoints, focus rings, chat bubbles, and skeleton loaders.
- `ui/components/primitives.py` — Reusable XSS-safe components: `kpi_card`, `section_header`, `risk_badge`, `status_chip`, `empty_state`, `info_callout`, `student_profile_header`, `progress_ring`, `progress_bar`, `skeleton_loader`.
- `ui/components/layout.py` — `render_grouped_sidebar()` and `render_top_bar()`.
- `ui/pages/` — Thin role portals (`login.py`, `student_portal.py`, `teacher_portal.py`, `admin_portal.py`).

## 3. Adding a New Page or Component
1. Create a thin render function in `ui/pages/` (or reuse an existing `ui/*.py` module).
2. Use `section_header()`, `kpi_card()`, `empty_state()`, `info_callout()`, and `style_plotly_chart()` instead of inline `<style>` or hardcoded hex colors.
3. Always escape dynamic text with `html.escape(...)` before passing into any custom HTML helper.
4. Register the page label and icon in `_nav_groups` inside `app.py`.

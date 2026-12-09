# WaterQualityAI dashboard appearance

This is a focused visual refinement of the existing Streamlit dashboard.
Keep its section order, analysis controls and scientific interpretation intact.

- Use a light main surface (`#FCFDFD`), a pale sidebar (`#F0F5F3`) and dark slate text (`#1C3035`).
- Reserve teal (`#0F766E`) for primary actions, selections, links and keyboard focus.
- Retain native warning and error colours so status is understandable independently of the accent.
- Use Streamlit's bundled sans-serif family for headings, controls, data labels and prose. Code retains its native monospace font.
- Set a 16 px body base and a fixed rem heading scale. Use tabular numerals for metrics.
- Use 8, 16, 24 and 32 px spacing steps, with more space above section headings than below them.
- Keep headings free of emojis. Use native Material symbols on action buttons and notices.
- Use native Streamlit theming in `.streamlit/config.toml`; keep spacing and state refinements in `assets/dashboard.css`.
- Preserve normal keyboard navigation, visible focus, browser zoom and reduced-motion preferences.

No navigation redesign, new analysis features, changed formulas or new data claims
are part of this appearance change.

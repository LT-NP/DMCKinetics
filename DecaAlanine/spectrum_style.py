"""Shared layout for the deca-alanine spectrum and structure panels."""

# Layout in inches: the structure row spans exactly the two plot areas.
FIGURE_WIDTH = 12.8
PLOTS_LEFT, PLOTS_RIGHT, PLOTS_GAP = 1.3, 12.7, 1.5
PLOTS_HEIGHT, XLABEL_SPACE, TITLE_SPACE = 4.2, 1.0, 0.6
STRUCTURE_ROW_HEIGHT = 5.0  # Target height; a wider structure makes the row shorter.

TITLE_SIZE = 23
AXIS_LABEL_SIZE = 21
Y_LABEL_SIZE = 25
TICK_LABEL_SIZE = 18
LEGEND_SIZE = 13
PANEL_LETTER_SIZE = 28
PANEL_LETTER_FONT = "P052"  # Palatino-style serif for the A, B, C, D labels.

SPECTRUM_STYLES = (
    ("md_constant", "MD samples w/ constant diffusion", "o-", "tab:orange"),
    ("dmc_constant", "DMC samples w/ constant diffusion", "^:", "tab:blue"),
    ("dmc_state", "DMC samples w/ state-dependent diffusion", "s-", "tab:green"),
)

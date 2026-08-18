# Helper functions for plotting

# Save plot with standard settings
save_publication_plot <- function(
    plot,
    filename,
    width = 10,
    height = 6,
    dpi = 300,
    path = "outputs/figures"
) {
    full_path <- file.path(path, filename)
    dir.create(path, recursive = TRUE, showWarnings = FALSE)
    ggsave(full_path, plot, width = width, height = height, dpi = dpi)
    cat(sprintf("Saved: %s\n", full_path))
}

# Format p-values
format_pvalue <- function(p) {
    ifelse(
        p < 0.001,
        "p < 0.001",
        ifelse(p < 0.01, sprintf("p = %.3f", p), sprintf("p = %.2f", p))
    )
}

# Add significance stars
add_significance_stars <- function(p) {
    ifelse(
        p < 0.001,
        "***",
        ifelse(p < 0.01, "**", ifelse(p < 0.05, "*", "ns"))
    )
}

# Custom color palettes
crop_colors <- c(
    "Maize" = "#5AB4AC",
    "Onion" = "#D4A574",
    "Potato" = "#C76D7E",
    "Sugar Beet" = "#8E7CC3",
    "Winter Cereals" = "#7FB069"
)

model_colors <- c(
    "TFT" = "#457B9D",
    "ViT" = "#E63946"
)

split_colors <- c(
    "Train" = "#A8DADC",
    "Validation" = "#457B9D",
    "Test" = "#1D3557"
)

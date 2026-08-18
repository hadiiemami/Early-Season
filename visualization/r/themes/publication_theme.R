# Publication-quality ggplot2 theme
# Clean, professional appearance suitable for academic papers

theme_publication <- function(base_size = 11, base_family = "sans") {
    theme_minimal(base_size = base_size, base_family = base_family) +
        theme(
            # Overall
            plot.title = element_text(
                face = "bold",
                size = rel(1.2),
                hjust = 0
            ),
            plot.subtitle = element_text(size = rel(1.0), hjust = 0),
            plot.caption = element_text(
                size = rel(0.8),
                hjust = 1,
                face = "italic"
            ),

            # Axes
            axis.title = element_text(face = "bold", size = rel(1.0)),
            axis.text = element_text(size = rel(0.9)),
            axis.line = element_line(color = "black", size = 0.5),
            axis.ticks = element_line(color = "black", size = 0.5),

            # Grid
            panel.grid.major = element_line(color = "gray90", size = 0.3),
            panel.grid.minor = element_blank(),
            panel.background = element_rect(fill = "white", color = NA),

            # Legend
            legend.title = element_text(face = "bold", size = rel(1.0)),
            legend.text = element_text(size = rel(0.9)),
            legend.key = element_blank(),
            legend.background = element_rect(fill = "white", color = NA),

            # Facets
            strip.background = element_rect(fill = "gray95", color = "gray70"),
            strip.text = element_text(face = "bold", size = rel(1.0)),

            # Margins
            plot.margin = margin(10, 10, 10, 10)
        )
}

# Alternative minimalist theme
theme_minimal_publication <- function(base_size = 11, base_family = "sans") {
    theme_minimal(base_size = base_size, base_family = base_family) +
        theme(
            plot.title = element_text(face = "bold", size = rel(1.2)),
            axis.title = element_text(face = "bold"),
            panel.grid.minor = element_blank(),
            panel.grid.major = element_line(color = "gray90", size = 0.3),
            legend.position = "bottom"
        )
}

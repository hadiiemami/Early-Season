#!/usr/bin/env Rscript

# Generate all publication-quality figures from exported data
# Author: Early-Season Crop Mapping Project
# Date: 2025

cat("\n========================================\n")
cat("GENERATING ALL FIGURES FOR PUBLICATION\n")
cat("========================================\n\n")

# Load required libraries
suppressPackageStartupMessages({
  library(tidyverse)
  library(ggplot2)
  library(scales)
  library(patchwork)
})

# Source theme and utilities
source("visualization/r/themes/publication_theme.R")
source("visualization/r/utils/plot_helpers.R")

# Setup output directory
output_dir <- "outputs/figures"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# Data directories
exploration_dir <- "exports/data/exploration"
training_dir <- "exports/data/training"
evaluation_dir <- "exports/data/evaluation"

cat("Loading data...\n")

# Check if files exist
check_file <- function(filepath) {
  if (!file.exists(filepath)) {
    cat(sprintf("WARNING: File not found: %s\n", filepath))
    return(FALSE)
  }
  return(TRUE)
}

# ============================================================================
# EXPLORATION FIGURES
# ============================================================================

cat("\n[1/6] Generating exploration figures...\n")

# Figure 1: Class Distribution
if (check_file(file.path(exploration_dir, "class_distribution.csv"))) {
  class_dist <- read_csv(file.path(exploration_dir, "class_distribution.csv"),
                         show_col_types = FALSE)
  
  p1 <- ggplot(class_dist, aes(x = factor(year), y = count, fill = crop_name)) +
    geom_bar(stat = "identity", position = "dodge", width = 0.7) +
    scale_fill_brewer(palette = "Set2") +
    labs(
      title = "Temporal Distribution of Crop Classes",
      x = "Year",
      y = "Number of Samples",
      fill = "Crop Type"
    ) +
    theme_publication() +
    theme(legend.position = "bottom")
  
  ggsave(file.path(output_dir, "01_class_distribution.png"), 
         p1, width = 10, height = 6, dpi = 300)
  cat("  Saved: 01_class_distribution.png\n")
}

# Figure 2: NDVI Temporal Progression
if (check_file(file.path(exploration_dir, "ndvi_temporal.csv"))) {
  ndvi_data <- read_csv(file.path(exploration_dir, "ndvi_temporal.csv"),
                        show_col_types = FALSE)
  
  p2 <- ggplot(ndvi_data, aes(x = week_label, y = ndvi_mean, 
                              color = crop_name, group = crop_name)) +
    geom_line(size = 1.5) +
    geom_point(size = 3) +
    geom_ribbon(aes(ymin = ndvi_mean - ndvi_std, 
                    ymax = ndvi_mean + ndvi_std,
                    fill = crop_name),
                alpha = 0.2, color = NA) +
    scale_color_brewer(palette = "Set2") +
    scale_fill_brewer(palette = "Set2") +
    labs(
      title = "NDVI Temporal Progression by Crop Type",
      x = "Temporal Window",
      y = "NDVI",
      color = "Crop Type",
      fill = "Crop Type"
    ) +
    theme_publication() +
    theme(legend.position = "bottom")
  
  ggsave(file.path(output_dir, "02_ndvi_temporal.png"), 
         p2, width = 10, height = 6, dpi = 300)
  cat("  Saved: 02_ndvi_temporal.png\n")
}

# Figure 3: Spectral Signatures
if (check_file(file.path(exploration_dir, "spectral_signatures.csv"))) {
  spectral_data <- read_csv(file.path(exploration_dir, "spectral_signatures.csv"),
                            show_col_types = FALSE)
  
  # Filter for Week 4
  spectral_w4 <- spectral_data %>% filter(week == 4)
  
  p3 <- ggplot(spectral_w4, aes(x = band, y = reflectance_mean, 
                                 color = crop_name, group = crop_name)) +
    geom_line(size = 1.2) +
    geom_point(size = 2.5) +
    scale_color_brewer(palette = "Set2") +
    labs(
      title = "Mean Spectral Signatures at Week 4",
      x = "Spectral Band",
      y = "Reflectance",
      color = "Crop Type"
    ) +
    theme_publication() +
    theme(
      legend.position = "bottom",
      axis.text.x = element_text(angle = 45, hjust = 1)
    )
  
  ggsave(file.path(output_dir, "03_spectral_signatures.png"), 
         p3, width = 11, height = 6, dpi = 300)
  cat("  Saved: 03_spectral_signatures.png\n")
}

# ============================================================================
# TRAINING FIGURES
# ============================================================================

cat("\n[2/6] Generating training figures...\n")

# Figure 4: Training Curves
if (check_file(file.path(training_dir, "training_history.csv"))) {
  training_history <- read_csv(file.path(training_dir, "training_history.csv"),
                               show_col_types = FALSE)
  
  # Accuracy curves for S4 scenario
  training_s4 <- training_history %>% filter(scenario == "S4")
  
  p4 <- ggplot(training_s4, aes(x = epoch)) +
    geom_line(aes(y = train_accuracy, color = "Training"), size = 1) +
    geom_line(aes(y = val_accuracy, color = "Validation"), size = 1) +
    facet_wrap(~model, ncol = 2) +
    scale_color_manual(values = c("Training" = "#457B9D", "Validation" = "#E63946")) +
    labs(
      title = "Training Progress - Scenario S4 (Full Season)",
      x = "Epoch",
      y = "Accuracy",
      color = "Split"
    ) +
    theme_publication() +
    theme(legend.position = "bottom")
  
  ggsave(file.path(output_dir, "04_training_curves.png"), 
         p4, width = 12, height = 5, dpi = 300)
  cat("  Saved: 04_training_curves.png\n")
}

# Figure 5: Model Comparison
if (check_file(file.path(training_dir, "model_comparison.csv"))) {
  model_comparison <- read_csv(file.path(training_dir, "model_comparison.csv"),
                               show_col_types = FALSE)
  
  p5 <- ggplot(model_comparison, aes(x = scenario, y = best_val_accuracy, 
                                     fill = model)) +
    geom_bar(stat = "identity", position = "dodge", width = 0.7) +
    geom_text(aes(label = sprintf("%.3f", best_val_accuracy)),
              position = position_dodge(width = 0.7),
              vjust = -0.5, size = 3) +
    scale_fill_manual(values = c("TFT" = "#457B9D", "ViT" = "#E63946")) +
    labs(
      title = "Model Performance Comparison Across Scenarios",
      x = "Scenario",
      y = "Best Validation Accuracy",
      fill = "Model"
    ) +
    theme_publication() +
    theme(legend.position = "bottom") +
    ylim(0, 1)
  
  ggsave(file.path(output_dir, "05_model_comparison.png"), 
         p5, width = 10, height = 6, dpi = 300)
  cat("  Saved: 05_model_comparison.png\n")
}

# ============================================================================
# EVALUATION FIGURES
# ============================================================================

cat("\n[3/6] Generating evaluation figures...\n")

# Figure 6: Test Set Performance
if (check_file(file.path(evaluation_dir, "evaluation_summary.csv"))) {
  eval_summary <- read_csv(file.path(evaluation_dir, "evaluation_summary.csv"),
                           show_col_types = FALSE)
  
  eval_long <- eval_summary %>%
    pivot_longer(cols = c(accuracy, precision, recall, f1_score),
                 names_to = "metric", values_to = "value")
  
  p6 <- ggplot(eval_long, aes(x = scenario, y = value, 
                              color = model, group = model)) +
    geom_line(size = 1) +
    geom_point(size = 2.5) +
    facet_wrap(~metric, nrow = 2) +
    scale_color_manual(values = c("TFT" = "#457B9D", "ViT" = "#E63946")) +
    labs(
      title = "Test Set Performance Metrics",
      x = "Scenario",
      y = "Score",
      color = "Model"
    ) +
    theme_publication() +
    theme(legend.position = "bottom") +
    ylim(0, 1)
  
  ggsave(file.path(output_dir, "06_test_performance.png"), 
         p6, width = 12, height = 8, dpi = 300)
  cat("  Saved: 06_test_performance.png\n")
}

# Figure 7: Per-Class Performance
if (check_file(file.path(evaluation_dir, "per_class_metrics.csv"))) {
  per_class <- read_csv(file.path(evaluation_dir, "per_class_metrics.csv"),
                        show_col_types = FALSE)
  
  # Filter for S4 scenario
  per_class_s4 <- per_class %>% filter(scenario == "S4")
  
  per_class_long <- per_class_s4 %>%
    pivot_longer(cols = c(precision, recall, f1_score),
                 names_to = "metric", values_to = "value")
  
  p7 <- ggplot(per_class_long, aes(x = crop_type, y = value, 
                                   fill = model)) +
    geom_bar(stat = "identity", position = "dodge", width = 0.7) +
    facet_wrap(~metric, nrow = 1) +
    scale_fill_manual(values = c("TFT" = "#457B9D", "ViT" = "#E63946")) +
    labs(
      title = "Per-Class Performance - Scenario S4",
      x = "Crop Type",
      y = "Score",
      fill = "Model"
    ) +
    theme_publication() +
    theme(
      legend.position = "bottom",
      axis.text.x = element_text(angle = 30, hjust = 1)
    ) +
    ylim(0, 1)
  
  ggsave(file.path(output_dir, "07_per_class_performance.png"), 
         p7, width = 14, height = 5, dpi = 300)
  cat("  Saved: 07_per_class_performance.png\n")
}

cat("\n========================================\n")
cat("FIGURE GENERATION COMPLETED\n")
cat("========================================\n")
cat(sprintf("\nAll figures saved to: %s\n", output_dir))
cat("\nGenerated figures:\n")
cat("  01_class_distribution.png\n")
cat("  02_ndvi_temporal.png\n")
cat("  03_spectral_signatures.png\n")
cat("  04_training_curves.png\n")
cat("  05_model_comparison.png\n")
cat("  06_test_performance.png\n")
cat("  07_per_class_performance.png\n")
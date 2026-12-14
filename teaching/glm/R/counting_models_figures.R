# Figures of slides/counting_models.qmd
# Run from teaching/glm: Rscript R/counting_models_figures.R
# Sizes in inches match the slide width at about 100 px per inch
# Data: species (Crawley, The R Book), horseshoe crabs (Agresti; weight in kg, color 1-4)

suppressMessages({
  library(ggplot2)
  library(MASS)
  library(pscl)
})

out <- "images"
font <- "Inter"
col_bar <- "#B9C8DA"   # observed
col_main <- "#2F5D8C"  # theoretical / model
col_pred <- "#E07B39"  # predicted
col_out <- "#D1495B"   # outside the band
col_ph <- c(basic = "#2F5D8C", neutral = "#3A9E6F", acidic = "#D1495B")

theme_slide <- function(size = 15) {
  theme_minimal(base_size = size, base_family = font) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      axis.line = element_line(colour = "grey35", linewidth = 0.5),
      axis.ticks = element_line(colour = "grey35"),
      axis.title = element_text(colour = "grey20"),
      axis.text = element_text(colour = "grey30"),
      strip.text = element_text(size = rel(1), colour = "grey15"),
      legend.position = "top",
      legend.title = element_blank(),
      plot.margin = margin(10, 15, 10, 10)
    )
}

save <- function(p, file, w, h) {
  ggsave(file.path(out, file), p, width = w, height = h, dpi = 200, bg = "white")
}

pmf_plot <- function(df, ylab = "P(Y = y)") {
  ggplot(df, aes(y, p)) +
    geom_col(fill = col_main, width = 0.75) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
    labs(x = "y", y = ylab) +
    theme_slide()
}

# Mixture of two Poisson distributions
k <- 0:24
mix <- rbind(
  data.frame(y = k, p = dpois(k, 2), panel = "italic(Y)*' | '*italic(X)==0 %~% P(2)"),
  data.frame(y = k, p = dpois(k, 10), panel = "italic(Y)*' | '*italic(X)==1 %~% P(10)"),
  data.frame(y = k, p = (dpois(k, 2) + dpois(k, 10)) / 2, panel = "italic(Y)~'(mixture)'")
)
mix$panel <- factor(mix$panel, levels = unique(mix$panel))
save(pmf_plot(mix) + facet_wrap(~panel, nrow = 1, labeller = label_parsed),
     "poisson_mix.png", 9.5, 4)

# Negative binomial NB(2, theta) and its Poisson limit
k <- 0:14
thetas <- c(1, 2, 5, 10, 100)
nb <- do.call(rbind, lapply(thetas, function(th)
  data.frame(y = k, p = dnbinom(k, mu = 2, size = th), panel = paste0("NB(2*','~", th, ")"))))
nb <- rbind(nb, data.frame(y = k, p = dpois(k, 2), panel = "P(2)"))
nb$panel <- factor(nb$panel, levels = unique(nb$panel))
save(pmf_plot(nb) + facet_wrap(~panel, nrow = 2, labeller = label_parsed),
     "negative_binomials.png", 9.5, 5.2)

# Zero-inflated distribution: ZIP(q = 0.3, lambda = 4)
k <- 0:13
zi <- data.frame(y = k, p = 0.7 * dpois(k, 4) + 0.3 * (k == 0))
p <- pmf_plot(zi) + scale_x_continuous(breaks = k)
save(p, "zero_inflated_dist.png", 4.6, 4)

# Graphical validation on simulated data: y_x vs hat y_x, band hat y_x +/- 2 sqrt(hat y_x)
set.seed(3)
classes <- function(gen, nx = 8) {
  x <- rep(seq(0, 2, length.out = 20), each = nx)
  y <- gen(exp(0.3 + 0.7 * x))
  fit <- glm(y ~ x, family = poisson)
  aggregate(cbind(y = y, yhat = fitted(fit)) ~ x, FUN = sum)
}
val <- rbind(
  cbind(classes(function(mu) rpois(length(mu), mu)), panel = "Data from the Poisson model"),
  cbind(classes(function(mu) rnbinom(length(mu), mu = mu, size = 1.5)), panel = "Overdispersed data"))
val$out <- abs(val$y - val$yhat) > 2 * sqrt(val$yhat)
band <- data.frame(yhat = seq(0, 1.05 * max(val$yhat), length.out = 200))
band$lo <- pmax(band$yhat - 2 * sqrt(band$yhat), 0)
band$hi <- band$yhat + 2 * sqrt(band$yhat)
p <- ggplot(val, aes(yhat, y)) +
  geom_ribbon(data = band, aes(x = yhat, ymin = lo, ymax = hi), inherit.aes = FALSE,
              fill = col_bar, alpha = 0.5) +
  geom_abline(slope = 1, intercept = 0, colour = "grey40", linetype = "dashed") +
  geom_point(aes(colour = out), size = 2.6) +
  scale_colour_manual(values = c(`FALSE` = col_main, `TRUE` = col_out), guide = "none") +
  facet_wrap(~panel) +
  labs(x = expression("Predicted count " * hat(y)[x]), y = expression("Observed count " * y[x])) +
  theme_slide() + theme(panel.grid.major.x = element_line(colour = "grey92"))
save(p, "validation_band.png", 9.5, 4)

# p_k vs hat p_k, Poisson model fitted to three kinds of simulated data
n <- 400
x <- runif(n, 0, 2)
mu <- exp(0.2 + 0.6 * x)
gens <- list("Poisson data" = rpois(n, mu),
             "Overdispersed data" = rnbinom(n, mu = mu, size = 1.2),
             "Zero-inflated data" = ifelse(runif(n) < 0.3, 0, rpois(n, 1.3 * mu)))
k <- 0:12
three <- do.call(rbind, lapply(names(gens), function(g) {
  y <- gens[[g]]
  lam <- fitted(glm(y ~ x, family = poisson))
  data.frame(k = k, p = sapply(k, function(j) mean(y == j)),
             phat = sapply(k, function(j) mean(dpois(j, lam))), panel = g)
}))
three$panel <- factor(three$panel, levels = names(gens))
p <- ggplot(three, aes(k)) +
  geom_col(aes(y = p, fill = "obs"), width = 0.75) +
  geom_line(aes(y = phat), colour = col_pred) +
  geom_point(aes(y = phat, colour = "pred"), size = 2.4) +
  scale_fill_manual(values = c(obs = col_bar), labels = expression("Empirical " * p[k])) +
  scale_colour_manual(values = c(pred = col_pred), labels = expression("Predicted " * hat(p)[k])) +
  scale_x_continuous(breaks = seq(0, 12, 3)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  facet_wrap(~panel) +
  labs(x = "k", y = "Probability") +
  theme_slide()
save(p, "distribution_three_cases.png", 9.5, 4.2)

# Plant species
sp <- read.table("R/data/species.txt", header = TRUE, stringsAsFactors = TRUE)
sp$pH <- factor(sp$pH, levels = c("high", "mid", "low"), labels = names(col_ph))
m_int <- glm(Species ~ pH * Biomass, family = poisson, data = sp)

# RR(acidic, basic) as a function of biomass (interaction model)
b <- coef(glm(Species ~ relevel(pH, "basic") * Biomass, family = poisson, data = sp))
rr <- data.frame(Biomass = seq(0, 10, length.out = 200))
rr$RR <- exp(b["relevel(pH, \"basic\")acidic"] +
             b["relevel(pH, \"basic\")acidic:Biomass"] * rr$Biomass)
p <- ggplot(rr, aes(Biomass, RR)) +
  geom_line(colour = col_main, linewidth = 1.3) +
  scale_x_continuous(breaks = seq(0, 10, 2)) +
  labs(x = "Biomass", y = "RR(acidic, basic)") +
  theme_slide() + theme(panel.grid.major.x = element_line(colour = "grey92"))
save(p, "biomass_interraction.png", 6.5, 3.8)

# Predicted vs observed counts
sp$fit <- fitted(m_int)
p <- ggplot(sp, aes(Species, fit, colour = pH)) +
  geom_abline(slope = 1, intercept = 0, colour = "grey60", linetype = "dashed") +
  geom_point(size = 2.6, alpha = 0.85) +
  scale_colour_manual(values = col_ph) +
  coord_equal(xlim = c(0, 45), ylim = c(0, 45)) +
  labs(x = expression("Observed count " * y[i]), y = expression("Predicted mean " * hat(y)[i])) +
  theme_slide() +
  theme(panel.grid.major.x = element_line(colour = "grey92"),
        legend.position = "inside", legend.position.inside = c(0.85, 0.2))
save(p, "species_prediction.png", 4.6, 4.4)

# Predictions by pH as a function of biomass
grid <- expand.grid(Biomass = seq(0, 10, length.out = 200), pH = levels(sp$pH))
grid$pH <- factor(grid$pH, levels = levels(sp$pH))
grid$fit <- predict(m_int, grid, type = "response")
max_bm <- tapply(sp$Biomass, sp$pH, max)
grid <- grid[grid$Biomass <= max_bm[as.character(grid$pH)], ]
p <- ggplot(sp, aes(Biomass, Species, colour = pH)) +
  geom_point(size = 2.4, alpha = 0.8) +
  geom_line(data = grid, aes(y = fit), linewidth = 1.2) +
  scale_colour_manual(values = col_ph, labels = c("basic pH", "neutral pH", "acidic pH")) +
  scale_x_continuous(breaks = seq(0, 10, 2)) +
  labs(x = "Biomass", y = "Number of species") +
  theme_slide() + theme(panel.grid.major.x = element_line(colour = "grey92"))
save(p, "prediction_by_ph.png", 6, 4.8)

# Empirical vs predicted distribution of the number of species
k <- 0:50
p_hat <- sapply(k, function(j) mean(dpois(j, sp$fit)))
p <- ggplot() +
  geom_histogram(data = sp, aes(Species, after_stat(density)), breaks = seq(0, 50, 5),
                 fill = col_bar, colour = "white") +
  geom_point(data = data.frame(k, p_hat), aes(k, p_hat), colour = col_pred, size = 2.2) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(x = "Number of species", y = "Probability") +
  theme_slide()
save(p, "distribution_species.png", 6.4, 4.6)

# Horseshoe crabs: observed vs expected counts
cr <- read.csv("R/data/crabs.csv")
n <- nrow(cr)
k <- 0:15
obs <- data.frame(k = k, count = sapply(k, function(j) sum(cr$satell == j)))

count_plot <- function(pred = NULL) {
  p <- ggplot(obs, aes(k, count)) +
    geom_col(fill = col_bar, width = 0.75) +
    scale_x_continuous(breaks = seq(0, 15, 3)) +
    scale_y_continuous(limits = c(0, 65), expand = expansion(mult = c(0, 0.02))) +
    labs(x = "Number of satellites", y = "Number of crabs") +
    theme_slide()
  if (!is.null(pred)) {
    p <- p + geom_line(data = pred, colour = col_pred, linewidth = 0.8) +
      geom_point(data = pred, colour = col_pred, size = 2.8)
  }
  p
}
expected <- function(probs) data.frame(k = k, count = n * colMeans(probs))

m_pois <- glm(satell ~ weight + color, family = poisson, data = cr)
m_nb <- glm.nb(satell ~ weight + color, data = cr)
m_zip <- zeroinfl(satell ~ weight | weight + color, dist = "poisson", data = cr)
m_zinb <- zeroinfl(satell ~ weight | weight + color, dist = "negbin", data = cr)

save(count_plot(), "zinb1.png", 5.5, 4.3)
save(count_plot(expected(sapply(k, function(j) dpois(j, fitted(m_pois))))), "zinb2.png", 5.5, 4.3)
save(count_plot(expected(sapply(k, function(j) dnbinom(j, mu = fitted(m_nb), size = m_nb$theta)))),
     "zinb3.png", 5.5, 4.3)
save(count_plot(expected(predict(m_zip, type = "prob")[, k + 1])), "zinb4.png", 5.5, 4.3)
save(count_plot(expected(predict(m_zinb, type = "prob")[, k + 1])), "zinb5.png", 5.5, 4.3)

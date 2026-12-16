if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)

# MovieLens 10M dataset:
# https://grouplens.org/datasets/movielens/10m/
# http://files.grouplens.org/datasets/movielens/ml-10m.zip

options(timeout = 120)

dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

# Final hold-out test set will be 10% of MovieLens data
set.seed(1, sample.kind="Rounding") # if using R 3.6 or later
# set.seed(1) # if using R 3.5 or earlier
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Make sure userId and movieId in final hold-out test set are also in edx set
final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Add rows removed from final hold-out test set back into edx set
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

rm(dl, ratings, movies, test_index, temp, movielens, removed)

##########################################################
# Phase 2: RMSE Metric & Internal Train/Test Split
##########################################################

if(!require(scales)) install.packages("scales", repos = "http://cran.us.r-project.org")
library(scales)

# Define Root Mean Squared Error (RMSE) loss function
RMSE <- function(true_ratings, predicted_ratings) {
  sqrt(mean((true_ratings - predicted_ratings)^2))
}

# Split edx into 80% train_set and 20% test_set (leaving final_holdout_test untouched)
set.seed(1, sample.kind = "Rounding")
test_index <- createDataPartition(y = edx$rating, times = 1, p = 0.2, list = FALSE)
train_set <- edx[-test_index, ]
temp <- edx[test_index, ]

# Ensure userId and movieId in test_set also appear in train_set
test_set <- temp %>%
  semi_join(train_set, by = "movieId") %>%
  semi_join(train_set, by = "userId")

# Add rows removed from test_set back into train_set
removed <- anti_join(temp, test_set,
                     by = c("userId", "movieId", "rating", "timestamp", "title", "genres"))
train_set <- rbind(train_set, removed)

rm(test_index, temp, removed)

# Verify internal split dimensions
dim(train_set)
dim(test_set)

##########################################################
# Exploratory Data Analysis (EDA) on edx
##########################################################

# Check structure and missing values
glimpse(edx)
colSums(is.na(edx))

# Key dataset summary statistics
edx_summary <- edx %>%
  summarize(
    n_ratings = n(),
    n_users = n_distinct(userId),
    n_movies = n_distinct(movieId),
    n_genre_combos = n_distinct(genres),
    mean_rating = mean(rating),
    sd_rating = sd(rating),
    min_date = as_datetime(min(timestamp)),
    max_date = as_datetime(max(timestamp))
  )
print(edx_summary)

# Rating frequency distribution (whole stars vs. half stars)
edx %>%
  count(rating) %>%
  mutate(pct = percent(n / sum(n), accuracy = 0.1)) %>%
  print()

# Extract release year from movie title and rating year from timestamp (for EDA)
edx_eda <- edx %>%
  mutate(
    release_year = as.integer(str_extract(title, "(?<=\\()\\d{4}(?=\\)\\s*$)")),
    rating_year  = year(as_datetime(timestamp))
  )

# Check that release_year parsed cleanly with zero NAs
sum(is.na(edx_eda$release_year))
range(edx_eda$release_year)

# Plot 1: Distribution of ratings
p1 <- edx %>%
  ggplot(aes(x = rating)) +
  geom_bar(fill = "steelblue", color = "white") +
  scale_x_continuous(breaks = seq(0.5, 5.0, 0.5)) +
  scale_y_continuous(labels = comma) +
  labs(title = "Distribution of Movie Ratings in edx",
       x = "Rating", y = "Number of Ratings") +
  theme_minimal()
print(p1)

# Plot 2: Number of ratings per movie (log scale)
p2 <- edx %>%
  count(movieId) %>%
  ggplot(aes(x = n)) +
  geom_histogram(bins = 30, fill = "steelblue", color = "white") +
  scale_x_log10(labels = comma) +
  labs(title = "Distribution of Ratings per Movie",
       x = "Number of Ratings (log10 scale)", y = "Number of Movies") +
  theme_minimal()
print(p2)

# Plot 3: Number of ratings per user (log scale)
p3 <- edx %>%
  count(userId) %>%
  ggplot(aes(x = n)) +
  geom_histogram(bins = 30, fill = "darkorange", color = "white") +
  scale_x_log10(labels = comma) +
  labs(title = "Distribution of Ratings per User",
       x = "Number of Ratings (log10 scale)", y = "Number of Users") +
  theme_minimal()
print(p3)

# Plot 4: Average rating by movie release year
p4 <- edx_eda %>%
  group_by(release_year) %>%
  summarize(avg_rating = mean(rating), n = n(), .groups = "drop") %>%
  ggplot(aes(x = release_year, y = avg_rating)) +
  geom_point(alpha = 0.6, color = "steelblue") +
  geom_smooth(method = "loess", se = FALSE, color = "firebrick") +
  labs(title = "Average Movie Rating by Release Year",
       x = "Release Year", y = "Average Rating") +
  theme_minimal()
print(p4)

# Free temporary EDA copy from memory
rm(edx_eda, p1, p2, p3, p4)

##########################################################
# Phase 3: Feature Engineering & Baseline Models
##########################################################

# Helper function to add engineered features consistently across datasets
add_features <- function(df) {
  df %>%
    mutate(release_year = as.integer(str_extract(title, "(?<=\\()\\d{4}(?=\\)\\s*$)")))
}

train_set <- add_features(train_set)
test_set  <- add_features(test_set)

# Model 1: Global Mean Baseline
mu <- mean(train_set$rating)
rmse_m1 <- RMSE(test_set$rating, mu)

rmse_results <- tibble(
  Model = "1. Global Mean Baseline",
  RMSE  = rmse_m1
)

# Model 2: Movie Effect (b_i)
movie_avgs <- train_set %>%
  group_by(movieId) %>%
  summarize(b_i = mean(rating - mu), .groups = "drop")

pred_m2 <- test_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  mutate(pred = mu + b_i) %>%
  pull(pred)

rmse_m2 <- RMSE(test_set$rating, pred_m2)
rmse_results <- bind_rows(
  rmse_results,
  tibble(Model = "2. Movie Effect", RMSE = rmse_m2)
)

# Model 3: Movie + User Effect (b_i + b_u)
user_avgs <- train_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  group_by(userId) %>%
  summarize(b_u = mean(rating - mu - b_i), .groups = "drop")

pred_m3 <- test_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  mutate(pred = mu + b_i + b_u) %>%
  pull(pred)

rmse_m3 <- RMSE(test_set$rating, pred_m3)
rmse_results <- bind_rows(
  rmse_results,
  tibble(Model = "3. Movie + User Effect", RMSE = rmse_m3)
)

print(rmse_results)
rm(movie_avgs, user_avgs, pred_m2, pred_m3)

##########################################################
# Regularization Tuning (Models 4 & 5)
##########################################################

# Model 4: Regularized Movie + User Effect
lambdas_m4 <- seq(3.0, 6.5, 0.5)

rmses_m4 <- sapply(lambdas_m4, function(l) {
  b_i <- train_set %>%
    group_by(movieId) %>%
    summarize(b_i = sum(rating - mu) / (n() + l), .groups = "drop")
  
  b_u <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    group_by(userId) %>%
    summarize(b_u = sum(rating - mu - b_i) / (n() + l), .groups = "drop")
  
  preds <- test_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    mutate(pred = mu + b_i + b_u) %>%
    pull(pred)
  
  RMSE(test_set$rating, preds)
})

best_lambda_m4 <- lambdas_m4[which.min(rmses_m4)]
rmse_m4 <- min(rmses_m4)

rmse_results <- bind_rows(
  rmse_results,
  tibble(Model = paste0("4. Regularized Movie + User (lambda = ", best_lambda_m4, ")"),
         RMSE  = rmse_m4)
)

# Model 5: Regularized Movie + User + Genre + Release Year Effect (clamped to [0.5, 5.0])
lambdas_m5 <- seq(3.5, 6.5, 0.5)

rmses_m5 <- sapply(lambdas_m5, function(l) {
  b_i <- train_set %>%
    group_by(movieId) %>%
    summarize(b_i = sum(rating - mu) / (n() + l), .groups = "drop")
  
  b_u <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    group_by(userId) %>%
    summarize(b_u = sum(rating - mu - b_i) / (n() + l), .groups = "drop")
  
  b_g <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    group_by(genres) %>%
    summarize(b_g = sum(rating - mu - b_i - b_u) / (n() + l), .groups = "drop")
  
  b_y <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    left_join(b_g, by = "genres") %>%
    group_by(release_year) %>%
    summarize(b_y = sum(rating - mu - b_i - b_u - b_g) / (n() + l), .groups = "drop")
  
  preds <- test_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    left_join(b_g, by = "genres") %>%
    left_join(b_y, by = "release_year") %>%
    mutate(pred = pmin(pmax(mu + b_i + b_u + coalesce(b_g, 0) + coalesce(b_y, 0), 0.5), 5.0)) %>%
    pull(pred)
  
  RMSE(test_set$rating, preds)
})

best_lambda_m5 <- lambdas_m5[which.min(rmses_m5)]
rmse_m5 <- min(rmses_m5)

rmse_results <- bind_rows(
  rmse_results,
  tibble(Model = paste0("5. Reg. Movie + User + Genre + Year (lambda = ", best_lambda_m5, ")"),
         RMSE  = rmse_m5)
)

print(rmse_results)

##########################################################
# Model 6: Matrix Factorization with recosystem
##########################################################

if(!require(recosystem)) install.packages("recosystem", repos = "http://cran.us.r-project.org")
library(recosystem)

set.seed(1, sample.kind = "Rounding")

# Format train_set and test_set for recosystem
train_reco <- data_memory(
  user_index = train_set$userId,
  item_index = train_set$movieId,
  rating     = train_set$rating,
  index1     = TRUE
)

test_reco <- data_memory(
  user_index = test_set$userId,
  item_index = test_set$movieId,
  index1     = TRUE
)

# Initialize recommender object and tune hyperparameters using 3-fold CV on train_set
r <- Reco()

opts_tuned <- r$tune(
  train_reco,
  opts = list(
    dim      = c(20, 30),
    lrate    = c(0.1),
    costp_l1 = 0,
    costq_l1 = 0,
    costp_l2 = c(0.05, 0.1),
    costq_l2 = c(0.1),
    nthread  = 4,
    niter    = 10,
    nfold    = 3
  )
)

print(opts_tuned$min)

# Train final Matrix Factorization model on train_set using tuned hyperparameters
r$train(train_reco, opts = c(opts_tuned$min, nthread = 4, niter = 20))

# Predict on internal test_set and clamp to valid rating bounds [0.5, 5.0]
pred_m6 <- r$predict(test_reco, out_memory())
pred_m6 <- pmin(pmax(pred_m6, 0.5), 5.0)

rmse_m6 <- RMSE(test_set$rating, pred_m6)

rmse_results <- bind_rows(
  rmse_results,
  tibble(Model = "6. Matrix Factorization (recosystem)", RMSE = rmse_m6)
)

print(rmse_results)

# Clean up large temporary objects from memory
rm(train_reco, test_reco, pred_m6, r)
gc()

##########################################################
# Phase 4: Final Model Training (Full edx) & Hold-Out Test
##########################################################

# Re-train the winning Matrix Factorization model on the entire edx dataset
set.seed(1, sample.kind = "Rounding")

edx_reco <- data_memory(
  user_index = edx$userId,
  item_index = edx$movieId,
  rating     = edx$rating,
  index1     = TRUE
)

holdout_reco <- data_memory(
  user_index = final_holdout_test$userId,
  item_index = final_holdout_test$movieId,
  index1     = TRUE
)

r_final <- Reco()
r_final$train(edx_reco, opts = c(opts_tuned$min, nthread = 4, niter = 20))

# Generate final predictions on final_holdout_test and clamp to [0.5, 5.0]
pred_final <- r_final$predict(holdout_reco, out_memory())
pred_final <- pmin(pmax(pred_final, 0.5), 5.0)

# Calculate Final Hold-Out RMSE (only evaluation on final_holdout_test)
final_rmse <- RMSE(final_holdout_test$rating, pred_final)

# Additional error diagnostics for the Results section
abs_errors <- abs(final_holdout_test$rating - pred_final)
final_metrics <- tibble(
  Metric = c(
    "Final Hold-Out RMSE",
    "Final Hold-Out MAE",
    "Predictions within +/- 0.5 stars",
    "Predictions within +/- 1.0 star"
  ),
  Value = c(
    sprintf("%.6f", final_rmse),
    sprintf("%.6f", mean(abs_errors)),
    percent(mean(abs_errors <= 0.5), accuracy = 0.1),
    percent(mean(abs_errors <= 1.0), accuracy = 0.1)
  )
)

cat("\n==========================================================\n")
cat(sprintf("FINAL HOLDOUT TEST RMSE: %.6f\n", final_rmse))
cat("==========================================================\n\n")
print(final_metrics)

# Free memory
rm(edx_reco, holdout_reco, pred_final, abs_errors, r_final)
gc()



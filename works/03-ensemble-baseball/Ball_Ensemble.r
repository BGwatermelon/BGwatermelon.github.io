##############################################################################
## GitHub & Ensemble Learning
## Predict 1987 log salary of MLB players from their 1986 and career statistics
## Models: Linear Regression, Regression Tree (CART), Random Forest, XGBoost
##############################################################################

## Libraries
library(rpart)        # Regression tree
library(rpart.plot)   # Tree plot
library(randomForest) # Random forest (bagging)
library(xgboost)      # XGBoost (boosting)
library(caTools)      # Data splitting

dir.create("plots", showWarnings = FALSE)

##############################################################################
## Data
##############################################################################
Baseball <- read.table("ball.txt", header = TRUE, sep = "", quote = "\"", dec = ".")
dim(Baseball)

## Salary is Logsalary before the log, so it would leak the answer.
## Id and Name are identifiers; Team86 / Team87 have too many levels for 263 players.
## League87 is 1987 information, so it is removed as well.
vars <- c("Bat86", "Hit86", "Hr86", "Run86", "Rb86", "Wlk86", "Yrs",
          "Batcr", "Hitcr", "Hrcr", "Runcr", "Rbcr", "Wlkcr",
          "League86", "Div86", "Puto86", "Asst86", "Err86", "Logsalary")
ball <- Baseball[, vars]
ball$League86 <- factor(ball$League86)
ball$Div86    <- factor(ball$Div86)
summary(ball$Logsalary)

## Training data and testing data (80 / 20)
set.seed(20261227)
split <- sample.split(ball$Logsalary, SplitRatio = 0.8)
train_data <- subset(ball, split == TRUE)
test_data  <- subset(ball, split == FALSE)
dim(train_data); dim(test_data)

mse  <- function(p, y) mean((p - y)^2)
rmse <- function(p, y) sqrt(mse(p, y))
y_test <- test_data$Logsalary

##############################################################################
## 1. Multiple linear regression
##############################################################################
lm.fit <- lm(Logsalary ~ ., data = train_data)
pred.lm <- predict(lm.fit, newdata = test_data)

##############################################################################
## 2. Regression tree (CART), pruned with the 1-SE rule
##############################################################################
set.seed(20261227)
tree.full <- rpart(Logsalary ~ ., data = train_data, method = "anova",
                   control = rpart.control(cp = 0.001, xval = 10))
cp.tab <- tree.full$cptable
best   <- which.min(cp.tab[, "xerror"])
cp.1se <- cp.tab[cp.tab[, "xerror"] <= cp.tab[best, "xerror"] + cp.tab[best, "xstd"], "CP"][1]
tree.fit <- prune(tree.full, cp = cp.1se)
pred.tree <- predict(tree.fit, newdata = test_data)

png("plots/tree.png", width = 1400, height = 900, res = 150)
rpart.plot(tree.fit, main = "Regression tree (1-SE pruned): log salary", roundint = FALSE)
dev.off()

##############################################################################
## 3. Random forest: choose mtry by OOB error
##############################################################################
p <- ncol(train_data) - 1
oob.mse <- sapply(1:p, function(m) {
  set.seed(20261227)
  tail(randomForest(Logsalary ~ ., data = train_data, ntree = 500, mtry = m)$mse, 1)
})
best.mtry <- which.min(oob.mse)

png("plots/rf_mtry.png", width = 1100, height = 750, res = 150)
plot(1:p, oob.mse, type = "b", pch = 19, xlab = "mtry", ylab = "OOB MSE",
     main = "Random forest: effect of mtry")
abline(v = best.mtry, col = "red", lty = 2)
dev.off()

set.seed(20261227)
rf.fit <- randomForest(Logsalary ~ ., data = train_data, ntree = 500,
                       mtry = best.mtry, importance = TRUE)
pred.rf <- predict(rf.fit, newdata = test_data)

png("plots/rf_importance.png", width = 1100, height = 900, res = 150)
varImpPlot(rf.fit, type = 1, main = "Random forest: variable importance (%IncMSE)")
dev.off()

##############################################################################
## 4. XGBoost: choose max_depth on a validation split inside the training data
##############################################################################
x.train <- model.matrix(Logsalary ~ . - 1, data = train_data)
x.test  <- model.matrix(Logsalary ~ . - 1, data = test_data)

params <- list(objective = "reg:squarederror", eval_metric = "rmse",
               max_depth = 3, eta = 0.05, subsample = 0.8,
               colsample_bytree = 0.8, tree_method = "hist")

set.seed(20261227)
val.index <- sample(seq_len(nrow(x.train)), size = floor(0.2 * nrow(x.train)))
d.inner <- xgb.DMatrix(x.train[-val.index, ], label = train_data$Logsalary[-val.index])
d.valid <- xgb.DMatrix(x.train[val.index, ],  label = train_data$Logsalary[val.index])

depths <- 1:8
valid.rmse <- sapply(depths, function(d) {
  pr <- params; pr$max_depth <- d
  set.seed(20261227)
  fit <- xgb.train(params = pr, data = d.inner, nrounds = 300, verbose = 0)
  rmse(predict(fit, d.valid), train_data$Logsalary[val.index])
})
best.depth <- depths[which.min(valid.rmse)]

png("plots/xgb_depth.png", width = 1100, height = 750, res = 150)
plot(depths, valid.rmse, type = "b", pch = 19, xlab = "max_depth",
     ylab = "Validation RMSE", main = "XGBoost: effect of max_depth")
abline(v = best.depth, col = "red", lty = 2)
dev.off()

params$max_depth <- best.depth
set.seed(20261227)
xgb.fit <- xgb.train(params = params,
                     data = xgb.DMatrix(x.train, label = train_data$Logsalary),
                     nrounds = 300, verbose = 0)
pred.xgb <- predict(xgb.fit, xgb.DMatrix(x.test))

##############################################################################
## Model comparison
##############################################################################
preds <- list("Linear regression" = pred.lm, "Regression tree" = pred.tree,
              "Random forest" = pred.rf, "XGBoost" = pred.xgb)
results <- data.frame(
  Model = names(preds),
  MSE   = sapply(preds, mse,  y = y_test),
  RMSE  = sapply(preds, rmse, y = y_test),
  row.names = NULL
)
results$MSE <- round(results$MSE, 3); results$RMSE <- round(results$RMSE, 3)
print(results)
write.csv(results, "model_metrics.csv", row.names = FALSE)

png("plots/pred_vs_obs.png", width = 1600, height = 450, res = 150)
par(mfrow = c(1, 4), mar = c(4, 4, 3, 1))
for (nm in names(preds)) {
  plot(preds[[nm]], y_test, xlim = c(4, 8), ylim = c(4, 8), pch = 19,
       col = adjustcolor("#1f6f69", 0.7), xlab = "Predicted", ylab = "Observed",
       main = sprintf("%s\nRMSE = %.3f", nm, rmse(preds[[nm]], y_test)), cex.main = 0.95)
  abline(0, 1, col = "red", lty = 2)
}
dev.off()

cat("\nTest players:", nrow(test_data), " Training players:", nrow(train_data), "\n")
cat("Tree leaves:", sum(tree.fit$frame$var == "<leaf>"), " cp (1-SE):", signif(cp.1se, 3), "\n")
cat("Best mtry:", best.mtry, " OOB MSE:", round(min(oob.mse), 4), "\n")
cat("Best max_depth:", best.depth, " Validation RMSE:", round(min(valid.rmse), 4), "\n")
cat("Top RF variables:\n"); print(head(sort(importance(rf.fit, type = 1)[, 1], decreasing = TRUE), 5))
cat("Tree splits:\n"); print(tree.fit$frame[tree.fit$frame$var != "<leaf>", c("var", "n")])

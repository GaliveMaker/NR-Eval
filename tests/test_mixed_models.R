# Numerical equivalence test on a small complete balanced software-test panel.
source("analysis/mixed_models.R",encoding="UTF-8")
set.seed(42)
n <- 36L;k <- 9L
question <- rep(1:n,each=k);model <- rep(1:k,n)
effect <- c(.9,.8,.7,.6,.5,.4,-.5,-.7,-.9)
d <- data.frame(question_id=factor(question),model=factor(model),
                domain=factor(rep(rep(1:6,each=6),each=k)),
                analysis_score=6+rep(rnorm(n,sd=.7),each=k)+effect[model]+rnorm(n*k,sd=.3))
fast <- fit_models(d,"balanced");standard <- fit_models(d,"standard")
stopifnot(abs(fast$test$F-standard$test$F)<1e-4,
          abs(fast$test$df2-standard$test$df2)<1e-3,
          max(abs(fast$pairs$p_tukey-standard$pairs$p.value))<1e-5)
d$group <- ifelse(as.integer(d$model)<=6,"closed","open")
group_fast <- fit_groups(d,"balanced");group_standard <- fit_groups(d,"standard")
stopifnot(abs(group_fast$df-group_standard$df)<1e-3,
          abs(group_fast$p-group_standard$p)<1e-5,
          abs(group_fast$estimate_closed_minus_open-group_standard$estimate_closed_minus_open)<1e-10)
cat("KR model, Tukey pairs and crossed-random-intercept group checks passed.\n")

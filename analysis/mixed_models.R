# Mixed effects: model fixed effect, domain block, question random intercept.
# Complete balanced panels use the equivalent within-question KR covariance/df.
# "standard" calls pbkrtest/lmerTest and emmeans directly.
suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(lmerTest))
suppressPackageStartupMessages(library(pbkrtest))
suppressPackageStartupMessages(library(jsonlite))
options(contrasts=c("contr.sum", "contr.poly"))

is_complete_panel <- function(d) {
  tab <- table(d$question_id,d$model)
  all(tab==1L) && all(tapply(as.character(d$domain),d$question_id,
                            function(x) length(unique(x)))==1L)
}

r_squared <- function(fit) {
  vf <- var(as.vector(model.matrix(fit)%*%fixef(fit)))
  vr <- sum(as.data.frame(VarCorr(fit))$vcov)
  # VarCorr includes the residual variance exactly once.
  c(marginal_R2=vf/(vf+vr),conditional_R2=(vf+vr-sigma(fit)^2)/(vf+vr))
}

fit_models <- function(d,method="balanced") {
  d$model <- factor(d$model);d$domain <- factor(d$domain)
  d$question_id <- factor(d$question_id)
  fit <- lmerTest::lmer(analysis_score ~ model + domain + (1|question_id),
                        data=d,REML=TRUE)
  n <- nlevels(d$question_id);k <- nlevels(d$model)
  if(method=="balanced") {
    stopifnot(is_complete_panel(d))
    if(isSingular(fit)) stop("Random-effect variance is on the boundary; use standard mode.")
    means <- tapply(d$analysis_score,d$model,mean)
    residual_df <- (n-1)*(k-1)
    Fvalue <- n*sum((means-mean(means))^2)/((k-1)*sigma(fit)^2)
    test <- list(F=unname(Fvalue),df1=k-1,df2=residual_df,
                 p=unname(pf(Fvalue,k-1,residual_df,lower.tail=FALSE)))
    combinations <- combn(names(means),2,simplify=FALSE)
    se <- sqrt(2*sigma(fit)^2/n)
    critical <- qtukey(.95,k,residual_df)/sqrt(2)
    pairs <- do.call(rbind,lapply(combinations,function(ab) {
      estimate <- unname(means[ab[1]]-means[ab[2]])
      data.frame(model_a=ab[1],model_b=ab[2],estimate=estimate,SE=se,
                 df=residual_df,t=estimate/se,
                 p_tukey=ptukey(abs(estimate/se)*sqrt(2),k,residual_df,
                                lower.tail=FALSE),
                 lower95=estimate-critical*se,upper95=estimate+critical*se)
    }))
  } else {
    a <- anova(fit,type=3,ddf="Kenward-Roger")["model",]
    test <- list(F=unname(a[["F value"]]),df1=unname(a[["NumDF"]]),
                 df2=unname(a[["DenDF"]]),p=unname(a[["Pr(>F)"]]))
    if(!requireNamespace("emmeans",quietly=TRUE)) stop("Install emmeans")
    emm <- emmeans::emmeans(fit,~model,lmer.df="kenward-roger",
                            pbkrtest.limit=nrow(d)+1)
    pairs <- as.data.frame(summary(emmeans::contrast(emm,"pairwise",adjust="tukey"),
                                  infer=c(TRUE,TRUE)))
  }
  list(test=c(test,as.list(r_squared(fit))),pairs=pairs,
       variance_components=as.data.frame(VarCorr(fit))[,c("grp","vcov")],
       singular=isSingular(fit),method=method)
}

fit_groups <- function(d,method="balanced") {
  d$group <- factor(d$group,levels=c("open","closed"))
  # Explicit treatment coding gives a direct closed-minus-open contrast.
  contrasts(d$group) <- contr.treatment(2,base=1)
  fit <- lmerTest::lmer(analysis_score ~ group + (1|model) + (1|question_id),
                        data=d,REML=TRUE)
  estimate <- unname(fixef(fit)["group2"])
  se <- sqrt(vcov(fit)["group2","group2"])
  if(method=="balanced") {
    stopifnot(is_complete_panel(d))
    if(isSingular(fit)) stop("Random-effect variance is on the boundary; use standard mode.")
    df <- nlevels(factor(d$model))-2
  } else df <- unname(anova(fit,ddf="Kenward-Roger")["group","DenDF"])
  list(estimate_closed_minus_open=estimate,SE=unname(se),t=estimate/se,df=df,
       p=2*pt(-abs(estimate/se),df),CI95=unname(estimate+c(-1,1)*qt(.975,df)*se),
       variance_components=as.data.frame(VarCorr(fit))[,c("grp","vcov")],
       singular=isSingular(fit),method=method)
}

main <- function(args) {
  if(length(args)<2) stop("Usage: Rscript analysis/mixed_models.R scores_long.csv output_dir [balanced|standard]")
  path <- args[1];out <- args[2];method <- if(length(args)>=3) args[3] else "balanced"
  stopifnot(method %in% c("balanced","standard"))
  d <- read.csv(path,encoding="UTF-8",stringsAsFactors=FALSE,
                check.names=FALSE)
  names(d) <- sub("^\ufeff","",names(d))
  required <- c("question_id","level","domain","model","score")
  stopifnot(all(required %in% names(d)),all(is.finite(d$score)),all(d$score>=0 & d$score<=10))
  stopifnot(!anyDuplicated(d[c("question_id","model")]))
  d$model <- factor(d$model);d$question_id <- factor(d$question_id)
  levels_order <- c("\u77e5\u8bc6\u8ba4\u77e5",
                    "\u7406\u89e3\u5e94\u7528",
                    "\u64cd\u4f5c\u65b9\u6848\u751f\u6210")
  weights <- setNames(c(.3,.3,.4),levels_order)
  if(!all(unique(d$level) %in% levels_order)) stop("Unknown level")
  results <- list()
  for(level in levels_order) {
    x <- d[d$level==level,,drop=FALSE]
    if(!nrow(x)) next
    x <- droplevels(x);x$analysis_score <- x$score
    results[[level]] <- fit_models(x,method)
  }
  # Each model's mean contribution equals its three-level weighted mean.
  if(all(levels_order %in% d$level)) {
    counts <- tapply(as.character(d$question_id),d$level,function(x)length(unique(x)))
    total <- length(unique(d$question_id))
    d$analysis_score <- d$score*weights[d$level]*total/counts[d$level]
    results$weighted_composite <- fit_models(d,method)
    script_arg <- commandArgs(FALSE)[grepl("^--file=",commandArgs(FALSE))]
    repo <- file.path(dirname(sub("^--file=","",script_arg[1])),"..")
    cfg <- fromJSON(file.path(repo,"configs/models.example.json"),simplifyVector=FALSE)$models
    types <- vapply(cfg,function(x)x$type,character(1))
    d$group <- unname(types[as.character(d$model)])
    if(!anyNA(d$group) && length(unique(d$group))==2) results$group_sensitivity <- fit_groups(d,method)
  }
  dir.create(out,recursive=TRUE,showWarnings=FALSE)
  write_json(results,file.path(out,"mixed_models.json"),pretty=TRUE,auto_unbox=TRUE,
              dataframe="rows",digits=12,null="null",na="null")
  writeLines(capture.output(sessionInfo()),file.path(out,"R_sessionInfo.txt"))
  cat("Saved mixed_models.json\n")
}
if(sys.nframe()==0L) main(commandArgs(trailingOnly=TRUE))

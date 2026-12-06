library(tidyverse)
set.seed(123)

train <- read_csv("data/train.csv")
test  <- read_csv("data/test.csv")
sub   <- read_csv("data/submission_template.csv")

dim(train)
dim(test)
dim(sub)

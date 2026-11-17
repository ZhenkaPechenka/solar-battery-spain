# Cross-check: recompute Shapley and Banzhaf in R from the coalition cache exported by Python.
#
# The Python pipeline writes data/processed/v_cache_*.csv (one row per coalition bitmask,
# columns: mask, coalition, v0, v1, ...). This script reads such a file and recomputes both
# indices from the SAME cached values, so any difference can only come from the index code.
# You can swap in the functions from your own thesis code (e.g. build_v_cache) here.
#
# Usage:  Rscript r/crosscheck_indices.R data/processed/v_cache_price_G3.csv

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) > 0) args[1] else "data/processed/v_cache_price_G3.csv"
cache <- read.csv(path, stringsAsFactors = FALSE)
v <- cache$v0                               # first value column (scalar game or first instance)
n <- as.integer(round(log2(nrow(cache))))
players <- strsplit(cache$coalition[nrow(cache)], ";")[[1]]
v <- v - v[1]                               # v(empty) = 0

popcount <- function(m) sum(as.integer(intToBits(m)))
shapley <- numeric(n); banzhaf <- numeric(n)
for (i in seq_len(n)) {
  bit <- bitwShiftL(1L, i - 1L)
  for (s in 0:(2^n - 1)) {
    if (bitwAnd(s, bit) != 0) next
    k <- popcount(s)
    marginal <- v[bitwOr(s, bit) + 1] - v[s + 1]
    shapley[i] <- shapley[i] + factorial(k) * factorial(n - k - 1) / factorial(n) * marginal
    banzhaf[i] <- banzhaf[i] + marginal / 2^(n - 1)
  }
}
out <- data.frame(player = players, shapley = shapley, banzhaf = banzhaf)
print(out)
cat(sprintf("Efficiency check: sum(Shapley) - v(N) = %.3e\n", sum(shapley) - v[length(v)]))

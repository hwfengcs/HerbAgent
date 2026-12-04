# 富集分析的 R 后端（仅依赖 base R，无需安装额外包）
# 方法与 clusterProfiler::enricher 一致：超几何检验 + Benjamini-Hochberg 校正，背景集为基因集库全部基因。
# 用法：Rscript enrich.R <gmt文件> <基因列表.txt> <输出.tsv> <最小重叠数>
args <- commandArgs(trailingOnly = TRUE)
gmt_file <- args[1]; gene_file <- args[2]; out_file <- args[3]; min_ov <- as.integer(args[4])

lines <- readLines(gmt_file, encoding = "UTF-8")
sets <- lapply(strsplit(lines, "\t"), function(x) {
  x <- x[x != ""]
  list(term = x[1], genes = unique(toupper(sub(",.*$", "", x[-1]))))
})
universe <- unique(unlist(lapply(sets, `[[`, "genes")))
query <- intersect(unique(toupper(readLines(gene_file, encoding = "UTF-8"))), universe)
N <- length(universe); n <- length(query)

rows <- lapply(sets, function(s) {
  ov <- intersect(query, s$genes); k <- length(ov); K <- length(s$genes)
  if (k < min_ov) return(NULL)
  data.frame(term = s$term, overlap = k, set_size = K, gene_ratio = paste0(k, "/", n),
             pvalue = phyper(k - 1, K, N - K, n, lower.tail = FALSE),
             genes = paste(sort(ov), collapse = "/"), stringsAsFactors = FALSE)
})
res <- do.call(rbind, rows)
if (is.null(res)) {
  res <- data.frame(term = character(), overlap = integer(), set_size = integer(), gene_ratio = character(),
                    pvalue = numeric(), genes = character(), stringsAsFactors = FALSE)
}
res$padj <- p.adjust(res$pvalue, method = "BH")
res <- res[order(res$pvalue), c("term", "overlap", "set_size", "gene_ratio", "pvalue", "padj", "genes")]
write.table(res, out_file, sep = "\t", quote = FALSE, row.names = FALSE, fileEncoding = "UTF-8")

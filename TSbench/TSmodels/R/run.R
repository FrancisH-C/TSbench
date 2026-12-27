# Run one function of a TSbench R file, for the Rscript backend (see backend.py).
#
# Usage: Rscript run.R request.json result.json
#
# The request holds the R files to source, the name of the function and its named
# arguments. The result holds the list the function returns and its warnings.

paths <- commandArgs(trailingOnly = TRUE)
request <- jsonlite::fromJSON(paths[1], simplifyVector = TRUE)
for (file in request$sources) source(file)
result <- tsbench_call(request$fun, request$args)
jsonlite::write_json(result, paths[2], digits = I(17), auto_unbox = TRUE)

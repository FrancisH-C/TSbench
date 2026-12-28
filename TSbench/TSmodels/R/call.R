# Call a function of TSbench and keep its warnings, for both backends (see backend.py).

tsbench_call <- function(fun, args) {
  #' The value of the function and the messages of its warnings
  #'
  #' @param fun Name of the function
  #' @param args Named list of its arguments
  warnings <- character(0)
  value <- withCallingHandlers(
    do.call(fun, args),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, warnings = warnings)
}

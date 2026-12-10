"""Rush Hour as a planning-as-search testbed.

Modules
  board        state representation, successor generator, goal test, parsers
  search       BFS, A*, weighted A*, greedy best-first, IDA*, exhaustive BFS
  heuristics   blocking, recursive blocking, sum (inadmissible), max
  abstraction  vehicle-subset abstraction heuristic (pattern database)
  generator    random and hill-climbing instance generators
  verifier     independent plan checker
  features     instance features for the difficulty analysis
  cli          command-line demo (python -m rushhour --help)
"""

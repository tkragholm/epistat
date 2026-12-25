# epistat-frame

Joins, grouping, sorting, expressions, and Parquet and CSV files on epistat's
`Table`, so that the table a file gives is the table a method reads. The
operators run on Arrow's kernels, copy no column they can share, and give the
same bytes at every number of threads.

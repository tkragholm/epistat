# Changelog

## [0.5.0] - unreleased

First release: Arrow record batches as tables and tables as batches, sharing the memory both ways. A table read from a batch borrows nothing, so it outlives the batch; `column` and `array` do the same for one column.

# epistat-arrow

Apache Arrow record batches as epistat tables, and back. A `RecordBatch`
becomes a `Table` that borrows the arrays' buffers, and a result `Table`
becomes a `RecordBatch`. This is the only epistat crate that depends on
`arrow-array`, so an Arrow release touches this crate alone.

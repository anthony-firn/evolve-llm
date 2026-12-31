These are an untrusted self-signed certificate for `a.test` and its test-only EC private key.
They are used solely by the in-memory TLS handshake test. The engine's TLS client does not trust
this certificate. Do not use this key outside tests.

`localhost.der` and `localhost-test-only-key.der` are a self-signed end-entity certificate for
`localhost` and `127.0.0.1` (P-256, valid until 2036) and its test-only key. The native loopback
test (`src/native_tests.rs`) trusts it explicitly for a local TLS server; nothing else does.

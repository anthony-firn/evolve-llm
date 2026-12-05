//! The engine's TLS client: rustls with ring, the Mozilla root store, TLS 1.2/1.3 and
//! certificate and hostname verification always on.

use std::sync::Arc;

pub fn config() -> Arc<rustls::ClientConfig> {
    let roots = rustls::RootCertStore { roots: webpki_roots::TLS_SERVER_ROOTS.to_vec() };
    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions().expect("TLS versions")
        .with_root_certificates(roots).with_no_client_auth();
    // Advertising h2 before implementing it would break connections that select it.
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Arc::new(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_an_untrusted_server_certificate_and_offers_only_http1() {
        use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
        let cert = CertificateDer::from(include_bytes!("../../tests/fixtures/tls/self-signed.der").to_vec());
        let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(include_bytes!("../../tests/fixtures/tls/test-only-key.der").to_vec()));
        let server = rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_safe_default_protocol_versions().unwrap().with_no_client_auth()
            .with_single_cert(vec![cert], key).unwrap();
        assert_eq!(config().alpn_protocols, vec![b"http/1.1".to_vec()]);
        let mut client = rustls::ClientConnection::new(config(), ServerName::try_from("a.test").unwrap()).unwrap();
        let mut server = rustls::ServerConnection::new(Arc::new(server)).unwrap();
        let mut rejected = false;
        for _ in 0..8 {
            let mut bytes = Vec::new();
            client.write_tls(&mut bytes).unwrap();
            server.read_tls(&mut &bytes[..]).unwrap();
            server.process_new_packets().unwrap();
            bytes.clear();
            server.write_tls(&mut bytes).unwrap();
            client.read_tls(&mut &bytes[..]).unwrap();
            match client.process_new_packets() {
                Err(rustls::Error::InvalidCertificate(_)) => { rejected = true; break; },
                Err(other) => panic!("Unexpected TLS error: {other}"),
                Ok(_) => {},
            }
        }
        assert!(rejected, "accepted an untrusted certificate");
    }
}

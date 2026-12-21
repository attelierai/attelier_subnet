//! Hippius App Engine gives each permitted service its own workload socket.
//! The gateway verifies the full signed observation, not the runner's HTTP status.
use base64::{engine::general_purpose::STANDARD, Engine};
use reqwest::{blocking::Client, redirect::Policy};
use serde_json::{json, Value};
use std::{io::Read, path::Path, time::Duration};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const GUEST: &str = "/run/hippius/guest.sock";

pub fn quote(data: &str) -> Result<Value> {
    collect(Path::new(GUEST), data)
}

fn guest(socket: &Path) -> Result<Client> {
    Ok(Client::builder()
        .unix_socket(socket.to_path_buf())
        .no_proxy()
        .redirect(Policy::none())
        .timeout(Duration::from_secs(8))
        .build()?)
}

fn collect(socket: &Path, data: &str) -> Result<Value> {
    const LIMIT: u64 = 256 * 1024;
    let digest = hex::decode(data)?;
    if digest.len() != 32 {
        return Err("invalid_report_data".into());
    }
    let binding = STANDARD.encode(digest);
    let response = guest(socket)?
        .post("http://localhost/v1/quote")
        .json(&json!({"user_data_b64":binding}))
        .send()?;
    if !response.status().is_success() {
        return Err("app_quote_unavailable".into());
    }
    let mut raw = String::new();
    response.take(LIMIT + 1).read_to_string(&mut raw)?;
    if raw.len() > LIMIT as usize {
        return Err("app_quote_too_large".into());
    }
    let doc: Value = serde_json::from_str(&raw)?;
    if doc["format"] != "hippius.app-workload-quote.v1" || doc["user_data_b64"] != binding {
        return Err("app_quote_binding".into());
    }
    let report = STANDARD.decode(doc["report_b64"].as_str().ok_or("missing_app_report")?)?;
    if report.len() != 1184 {
        return Err("invalid_app_report".into());
    }
    // Preserve the wire bytes so the verifier can check the original document.
    Ok(json!({"quote":hex::encode(report), "eventLog":raw}))
}

// The guest holds a distinct owner master seed per app. The derived control
// key lives only in memory.
pub fn control_key() -> Result<attelier_api_miner::ControlKey> {
    derived_control(Path::new(GUEST))
}

fn derived_control(socket: &Path) -> Result<attelier_api_miner::ControlKey> {
    use zeroize::Zeroizing;
    let response = guest(socket)?
        .post("http://localhost/v1/derive-key")
        .json(&json!({"path":"attelier/worker/v1","purpose":"control"}))
        .send()?;
    if !response.status().is_success() {
        return Err("app_identity_unavailable".into());
    }
    let mut raw = Zeroizing::new(Vec::new());
    response.take(4097).read_to_end(&mut raw)?;
    if raw.len() > 4096 {
        return Err("app_identity_too_large".into());
    }
    #[derive(serde::Deserialize)]
    struct Derived<'a> {
        key_b64: &'a str,
    }
    let derived: Derived = serde_json::from_slice(&raw).map_err(|_| "app_identity_invalid")?;
    let seed = Zeroizing::new(
        STANDARD
            .decode(derived.key_b64)
            .map_err(|_| "app_identity_invalid")?,
    );
    let bytes: &[u8; 32] = seed
        .as_slice()
        .try_into()
        .map_err(|_| "app_identity_length")?;
    if *bytes == [0; 32] {
        return Err("app_identity_invalid".into());
    }
    Ok(attelier_api_miner::ControlKey::from_seed(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write, os::unix::net::UnixListener, thread};

    #[test]
    fn guest_derivation_survives_restart_and_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("guest.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let guest = thread::spawn(move || {
            for byte in [1, 1, 2, 0] {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(3)))
                    .unwrap();
                let mut buf = Vec::new();
                while !buf.ends_with(b"}") {
                    let mut b = [0; 512];
                    let n = stream.read(&mut b).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&b[..n]);
                }
                assert!(buf.starts_with(b"POST /v1/derive-key HTTP/1.1"));
                let response = json!({"key_b64":STANDARD.encode([byte;32])}).to_string();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                    response.len(),
                    response
                )
                .unwrap();
            }
        });
        let first = derived_control(&path).unwrap().public();
        assert_eq!(first, derived_control(&path).unwrap().public());
        assert_ne!(first, derived_control(&path).unwrap().public());
        assert!(derived_control(&path).is_err());
        guest.join().unwrap();
        assert!(derived_control(&path).is_err());
    }

    #[test]
    fn guest_socket_checks_binding_and_preserves_wire_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("guest.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let bound = STANDARD.encode([1; 32]);
        let raw = json!({
            "format":"hippius.app-workload-quote.v1","user_data_b64":bound,
            "report_b64":STANDARD.encode([7;1184])
        })
        .to_string();
        let expected = raw.clone();
        let guest = thread::spawn(move || {
            for response in [raw.clone(), raw.replace(&bound, "wrong"), "{}".into()] {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(3)))
                    .unwrap();
                let mut buf = Vec::new();
                let body = json!({"user_data_b64":bound}).to_string();
                while !buf.ends_with(body.as_bytes()) {
                    let mut b = [0; 512];
                    let n = stream.read(&mut b).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&b[..n]);
                }
                assert!(buf.starts_with(b"POST /v1/quote HTTP/1.1"));
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                    response.len(),
                    response
                )
                .unwrap();
            }
        });
        let hash = "01".repeat(32);
        let good = collect(&path, &hash).unwrap();
        assert_eq!(good["quote"], "07".repeat(1184));
        assert_eq!(good["eventLog"], expected);
        assert!(collect(&path, &hash).is_err());
        assert!(collect(&path, &hash).is_err());
        guest.join().unwrap();
        assert!(collect(&path, &hash).is_err());
    }
}

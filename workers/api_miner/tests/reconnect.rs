use std::{
    net::TcpListener,
    process::Command,
    thread,
    time::{Duration, Instant},
};

#[test]
fn continuous_miner_retries_coordinator_disconnect_without_serving_stale_work() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    for platform in ["hippius", "phala"] {
        let dir = tempfile::tempdir().unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_attelier-api-miner"))
            .env_clear()
            .env("ATTELIER_TEE_PROVIDER", platform)
            .env(
                "ATTELIER_COORDINATOR_URL",
                format!("https://{}", listener.local_addr().unwrap()),
            )
            .env("ATTELIER_WORKER_ID", "worker")
            .env("ATTELIER_MINER_ID", "miner")
            .env("ATTELIER_MINER_STATE_DIR", dir.path())
            .arg("run")
            .spawn()
            .unwrap();
        let mut attempts = 0;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(8) && child.try_wait().unwrap().is_none() {
            if let Ok((stream, _)) = listener.accept() {
                drop(stream);
                attempts += 1;
                if attempts == 2 {
                    break;
                }
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        child.wait().unwrap();
        assert_eq!(attempts, 2);
        assert!(start.elapsed() >= Duration::from_secs(2));
        assert!(!dir.path().join("attestation.json").exists());
    }
}

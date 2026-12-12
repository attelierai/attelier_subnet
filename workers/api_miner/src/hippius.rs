//! Only public SNP evidence crosses this boundary. Admission belongs to the verifier.
use serde_json::{json, Value};
use std::{env, fs, process::Command};

pub fn quote(data: &str) -> Result<Value, Box<dyn std::error::Error>> {
    if data.len() != 64 || !data.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid_report_data".into());
    }
    let path = env::var("ATTELIER_SNP_BOOT_EVIDENCE")?;
    if fs::metadata(&path)?.len() > 1_048_576 {
        return Err("invalid_snp_boot_evidence".into());
    }
    let boot = fs::read_to_string(path)?;
    let evidence: Value = serde_json::from_str(&boot)?;
    if evidence["kbs_evidence"]["snp_report_hex"]
        .as_str()
        .is_none()
    {
        return Err("missing_snp_boot_report".into());
    }
    // Forward only the public fields consumed by the independent verifier.
    let kbs = &evidence["kbs_evidence"];
    let log = json!({
        "vm_id":evidence["vm_id"],"expected_measurement_hex":evidence["expected_measurement_hex"],
        "kbs_evidence":{"vm_id":kbs["vm_id"],"measurement_hex":kbs["measurement_hex"],
            "snp_report_hex":kbs["snp_report_hex"],"vcek_chain_pem":kbs["vcek_chain_pem"]}
    });
    let report = Command::new("/usr/local/bin/hippius-snp")
        .env_clear()
        .args(["collect", &format!("{data}{}", "0".repeat(64))])
        .output()?;
    if !report.status.success() || report.stdout.len() != 1184 {
        return Err("snp_collection_failed".into());
    }
    Ok(json!({"quote":hex::encode(report.stdout),"eventLog":log.to_string()}))
}

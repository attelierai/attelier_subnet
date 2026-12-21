mod app_engine;
mod hippius;
use attelier_api_miner::{
    attestation_report_data_v2, enrollment_evidence, pause_requested, phala_quote, phala_vm_config,
    Attestation, ControlKey, Coordinator, DirectProvider, DurableState, Keys, Worker,
};
use fs2::FileExt;
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicI64, Ordering},
    thread,
    time::Duration,
};

fn control_key(path: &Path) -> Result<ControlKey, Box<dyn std::error::Error>> {
    if env::var("ATTELIER_TEE_PROVIDER").as_deref() == Ok("hippius-app") {
        return app_engine::control_key();
    }
    Ok(ControlKey::load_or_create(path)?)
}

fn usage() {
    eprintln!("usage: attelier-api-miner doctor|identity|evidence|attest|pause|resume|status|run-once|run");
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let command = env::args().nth(1).unwrap_or_else(|| "help".into());
    let root =
        PathBuf::from(env::var("ATTELIER_MINER_STATE_DIR").unwrap_or_else(|_| "state".into()));
    let state = root.join("state.json");
    let key = root.join("worker.ed25519");
    match command.as_str() {
        "doctor" => {
            let _ = control_key(&key)?;
            for name in [
                "BYTEPLUS_API_KEY",
                "KLING_ACCESS_KEY",
                "KLING_SECRET_KEY",
                "GOOGLE_CLOUD_ACCESS_TOKEN",
                "FAL_KEY",
                "ATLASCLOUD_API_KEY",
                "KIE_API_KEY",
                "HIGGSFIELD_API_KEY",
            ] {
                let configured = DirectProvider::setting_available(name);
                println!(
                    "{name}={}",
                    if configured { "configured" } else { "missing" }
                );
            }
            println!("state={}", root.display());
        }
        "identity" => {
            let keys = control_key(&key)?;
            println!(
                "workerId={}",
                env::var("ATTELIER_WORKER_ID").unwrap_or_else(|_| "unconfigured".into())
            );
            println!(
                "minerId={}",
                env::var("ATTELIER_MINER_ID").unwrap_or_else(|_| "unconfigured".into())
            );
            println!("signingPublicKey={}", keys.public());
        }
        "evidence" => {
            let _lock = ProcessLock::acquire(&root)?;
            enrollment(&key)?;
        }
        "pause" | "resume" => {
            // Do not rewrite state.json here: a running worker may be flushing
            // an accepted paid request.  The worker checks this atomically
            // created control file both before claiming and before submit.
            set_pause(&root, command == "pause")?;
            println!(
                "worker={}",
                if command == "pause" {
                    "paused"
                } else {
                    "ready"
                }
            );
        }
        "status" => {
            let current = DurableState::load(&state)?;
            println!(
                "paused={} accepted_attempts={}",
                pause_requested(&state, &current),
                current.accepted.len()
            );
        }
        "attest" => {
            let _lock = ProcessLock::acquire(&root)?;
            attest(&root, &state, &key, &Keys::fresh())?;
        }
        "run-once" | "run" => {
            let _lock = ProcessLock::acquire(&root)?;
            let continuous = command == "run";
            if env::var("ATTELIER_TEE_PROVIDER").as_deref() == Ok("hippius-app") {
                if env::var("ATTELIER_ATLAS_PROVISION").as_deref() == Ok("attested") {
                    return Err("app_engine_requires_owner_secrets".into());
                }
                // Owner-only logs allow registration without SSH. This alone
                // grants no session; the fresh guest quote is still mandatory.
                println!("signingPublicKey={}", control_key(&key)?.public());
            }
            let runtime = Keys::fresh();
            let offers =
                offers_from_config(&env::var("ATTELIER_MINER_OFFERS").unwrap_or_default())?;
            let max_concurrency = max_concurrency_from_env()?;
            let keepalive_interval = keepalive_interval_from_env()?;
            let mut renew_offers_at = 0;
            let mut needs_attestation = true;
            let mut retry_seconds = 2;
            let mut provision = None;
            let mut recover_runtime = true;
            loop {
                let current = DurableState::load(&state)?;
                if pause_requested(&state, &current) {
                    if continuous {
                        thread::sleep(Duration::from_secs(2));
                        continue;
                    }
                    return Err("worker_paused".into());
                }
                let attestation_path = env::var("ATTELIER_TEE_ATTESTATION_FILE")
                    .unwrap_or_else(|_| root.join("attestation.json").display().to_string());
                let renew = needs_attestation
                    || fs::read(&attestation_path)
                        .ok()
                        .and_then(|v| serde_json::from_slice::<Attestation>(&v).ok())
                        .is_none_or(|a| a.expires_at <= attelier_api_miner::now_ms() + 60_000);
                if renew {
                    // Do not claim or advertise with the old session after a failed
                    // renewal. A fresh challenge is required for each attempt.
                    provision = match attest(&root, &state, &key, &runtime) {
                        Ok(grant) => grant,
                        Err(_) if continuous => {
                            needs_attestation = true;
                            eprintln!("attestation_failed retry_seconds={retry_seconds}");
                            thread::sleep(Duration::from_secs(retry_seconds));
                            retry_seconds = (retry_seconds * 2).min(60);
                            continue;
                        }
                        Err(error) => return Err(error),
                    };
                    needs_attestation = false;
                    retry_seconds = 2;
                    renew_offers_at = 0;
                }
                match run_once(
                    &root,
                    &state,
                    &runtime,
                    provision.as_ref(),
                    recover_runtime,
                    &offers,
                    &mut renew_offers_at,
                    if continuous { max_concurrency } else { 1 },
                    keepalive_interval,
                ) {
                    Ok(()) => recover_runtime = false,
                    Err(error) if continuous => {
                        if matches!(error.downcast_ref::<attelier_api_miner::Error>(),
                            Some(attelier_api_miner::Error::Provider(code))
                                if matches!(code.as_str(), "coordinator:401" | "coordinator:403"))
                        {
                            needs_attestation = true;
                        }
                        eprintln!("run_error={error}");
                    }
                    Err(error) => return Err(error),
                }
                if !continuous {
                    break;
                }
                thread::sleep(Duration::from_secs(2));
            }
        }
        _ => usage(),
    }
    Ok(())
}

/// Advisory OS lock which is released if the process dies. The file is only a
/// diagnostic record, never a stale PID gate that blocks crash recovery.
struct ProcessLock(fs::File);
impl ProcessLock {
    fn acquire(root: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        fs::create_dir_all(root)?;
        let path = root.join("worker.lock");
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false) // Only rewrite the PID after acquiring the lock.
            .open(&path)?;
        file.try_lock_exclusive()
            .map_err(|_| "worker_already_running")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        }
        use std::io::Write;
        file.set_len(0)?;
        writeln!(file, "pid={}", std::process::id())?;
        file.sync_all()?;
        Ok(Self(file))
    }
}
impl Drop for ProcessLock {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.0);
    }
}

fn set_pause(root: &Path, paused: bool) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(root)?;
    let pause = root.join("pause.flag");
    let resume = root.join("resume.flag");
    if paused {
        let _ = fs::remove_file(&resume);
        if !pause.exists() {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&pause)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&pause, fs::Permissions::from_mode(0o600))?;
            }
            use std::io::Write;
            writeln!(file, "pausedAt={}", attelier_api_miner::now_ms())?;
            file.sync_all()?;
        }
    } else {
        let _ = fs::remove_file(&pause);
        if !resume.exists() {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&resume)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&resume, fs::Permissions::from_mode(0o600))?;
            }
            use std::io::Write;
            writeln!(file, "resumedAt={}", attelier_api_miner::now_ms())?;
            file.sync_all()?;
        }
    }
    fs::File::open(root)?.sync_all()?;
    Ok(())
}

fn attest(
    root: &Path,
    state: &Path,
    key: &Path,
    runtime: &Keys,
) -> Result<Option<zeroize::Zeroizing<String>>, Box<dyn std::error::Error>> {
    let coordinator =
        env::var("ATTELIER_COORDINATOR_URL").map_err(|_| "ATTELIER_COORDINATOR_URL is required")?;
    let worker_id = env::var("ATTELIER_WORKER_ID").map_err(|_| "ATTELIER_WORKER_ID is required")?;
    let miner_id = env::var("ATTELIER_MINER_ID").map_err(|_| "ATTELIER_MINER_ID is required")?;
    let control_key = control_key(key)?;
    let control = Coordinator::new(&coordinator, worker_id, miner_id, runtime.clone())?;
    let nonce = control.challenge(&control_key)?;
    let report_data = attestation_report_data_v2(
        &nonce,
        &control_key.public(),
        &runtime.public(),
        &runtime.encryption_public(),
    )?;
    let quote = match env::var("ATTELIER_TEE_PROVIDER").as_deref() {
        Ok("hippius-app") => app_engine::quote(&report_data)?,
        Ok("hippius") => hippius::quote(&report_data)?,
        Ok("phala") | Err(env::VarError::NotPresent) => phala_quote(&report_data)?,
        _ => return Err("unsupported_tee_provider".into()),
    };
    let (attestation, session_id, provision) =
        control.attest_with_provision(&control_key, &nonce, &report_data, &quote)?;
    fs::write(
        root.join("attestation.json"),
        serde_json::to_vec(&attestation)?,
    )?;
    let mut current = DurableState::load(state)?;
    current.session_id = Some(session_id);
    current.save(state)?;
    println!("attestation=verified expiresAt={}", attestation.expires_at);
    Ok(provision)
}

/// Emits public evidence only. The CVM bootstrap transports it to the private
/// enrollment collector; the worker neither self-verifies nor self-admits.
fn enrollment(key: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let challenge = env::var("ATTELIER_ENROLLMENT_CHALLENGE")
        .map_err(|_| "ATTELIER_ENROLLMENT_CHALLENGE is required")?;
    let worker_id = env::var("ATTELIER_WORKER_ID").map_err(|_| "ATTELIER_WORKER_ID is required")?;
    let miner_id = env::var("ATTELIER_MINER_ID").map_err(|_| "ATTELIER_MINER_ID is required")?;
    let control = control_key(key)?;
    let runtime = Keys::fresh();
    let report_data = attestation_report_data_v2(
        &challenge,
        &control.public(),
        &runtime.public(),
        &runtime.encryption_public(),
    )?;
    if env::var("ATTELIER_TEE_PROVIDER").as_deref() == Ok("hippius-app") {
        let quote = app_engine::quote(&report_data)?;
        let evidence = serde_json::json!({
            "platform":"hippius_snp",
            "miner":{"id":miner_id,"workerId":worker_id,"publicKey":control.public()},
            "challenge":challenge,
            "evidence":{"reportData":report_data,"quote":quote,
                        "runtimeSigningPublicKey":runtime.public(),
                        "runtimeEncryptionPublicKey":runtime.encryption_public()}
        });
        println!("{evidence}");
        return Ok(());
    }
    if env::var_os("ATTELIER_TEE_PROVIDER").is_some()
        && env::var("ATTELIER_TEE_PROVIDER").as_deref() != Ok("phala")
    {
        return Err("phala_enrollment_only".into());
    }
    let quote = phala_quote(&report_data)?;
    let vm_config = phala_vm_config()?;
    println!(
        "{}",
        serde_json::to_string(&enrollment_evidence(
            &miner_id,
            &worker_id,
            &control.public(),
            &runtime.public(),
            &runtime.encryption_public(),
            &challenge,
            &quote,
            &vm_config,
        )?)?
    );
    Ok(())
}

fn publish_offers(
    control: &Coordinator,
    attestation_expires_at: i64,
    offers: &[Offer],
    default_provider: Option<&str>,
    enabled_providers: &[String],
    provider: &DirectProvider,
) -> attelier_api_miner::Result<i64> {
    let now = attelier_api_miner::now_ms();
    let expires_at = (now + 300_000).min(attestation_expires_at);
    if expires_at <= now {
        return Err(attelier_api_miner::Error::Protocol(
            "attestation_not_current",
        ));
    }
    let floor = env::var("ATTELIER_ATLAS_MIN_BALANCE_MICROUSD").ok();
    let mut funded = None;
    for offer in offers {
        let offer_provider = offer.provider.as_deref().or(default_provider).ok_or(
            attelier_api_miner::Error::Protocol("offer_provider_required"),
        )?;
        if !enabled_providers.iter().any(|p| p == offer_provider) {
            return Err(attelier_api_miner::Error::Provider(format!(
                "offer provider {offer_provider} is not enabled"
            )));
        }
        let guarded = offer_provider == "atlascloud" && floor.is_some();
        if guarded
            && !*funded.get_or_insert_with(|| {
                floor
                    .as_ref()
                    .and_then(|v| v.parse::<u64>().ok())
                    .filter(|minimum| *minimum > 0)
                    .is_some_and(|minimum| {
                        provider
                            .atlas_balance_micros()
                            .is_some_and(|v| v >= minimum)
                    })
            })
        {
            continue;
        }
        let mut body = serde_json::Map::new();
        body.insert("provider".into(), serde_json::json!(offer_provider));
        body.insert("model".into(), serde_json::json!(offer.model));
        body.insert("modality".into(), serde_json::json!(offer.modality));
        if let Some(flat) = offer.quote_microusd {
            body.insert("quoteMicrousd".into(), serde_json::json!(flat));
        }
        if let Some(per_sec) = offer.quote_microusd_per_second {
            body.insert("quoteMicrousdPerSecond".into(), serde_json::json!(per_sec));
        }
        if let Some(by_dur) = &offer.quotes_by_duration {
            body.insert("quotesByDuration".into(), serde_json::json!(by_dur));
        }
        let expiry = if guarded {
            expires_at.min(now + 120_000)
        } else {
            expires_at
        };
        body.insert("expiresAt".into(), serde_json::json!(expiry));
        control.offer(serde_json::Value::Object(body))?;
    }
    Ok(now)
}

#[allow(clippy::too_many_arguments)] // Keep the runtime credentials borrowed for a single iteration.
fn run_once(
    root: &Path,
    state: &Path,
    runtime: &Keys,
    provision: Option<&zeroize::Zeroizing<String>>,
    recover_runtime: bool,
    offers: &[Offer],
    renew_offers_at: &mut i64,
    max_concurrency: usize,
    keepalive_interval: Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    let coordinator =
        env::var("ATTELIER_COORDINATOR_URL").map_err(|_| "ATTELIER_COORDINATOR_URL is required")?;
    let worker_id = env::var("ATTELIER_WORKER_ID").map_err(|_| "ATTELIER_WORKER_ID is required")?;
    let miner_id = env::var("ATTELIER_MINER_ID").map_err(|_| "ATTELIER_MINER_ID is required")?;
    let attestation_path = env::var("ATTELIER_TEE_ATTESTATION_FILE")
        .unwrap_or_else(|_| root.join("attestation.json").display().to_string());
    let attestation: Attestation = serde_json::from_slice(&fs::read(attestation_path)?)?;
    let session_id = DurableState::load(state)?
        .session_id
        .ok_or("attestation_required")?;
    let control = Coordinator::new(
        &coordinator,
        worker_id.clone(),
        miner_id.clone(),
        runtime.clone(),
    )?
    .with_session(session_id);
    let provider = if env::var("ATTELIER_ATLAS_PROVISION").as_deref() == Ok("attested") {
        let providers = env::var("ATTELIER_PROVIDERS")?
            .split(',')
            .map(|v| v.trim().to_owned())
            .collect::<Vec<_>>();
        DirectProvider::with_attested_atlas(
            &providers,
            provision.ok_or("atlas_provision_missing")?,
        )?
    } else {
        direct_provider_from_env()?
    };
    let enabled_providers = provider.enabled_providers();
    let default_provider = env::var("ATTELIER_PROVIDER")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            if enabled_providers.len() == 1 {
                enabled_providers.first().cloned()
            } else {
                None
            }
        });
    let attestation_expires_at = attestation.expires_at;
    let worker = Worker {
        worker_id,
        miner_id,
        keys: runtime.clone(),
        attestation,
        state_path: state.to_path_buf(),
        provider,
    };
    if recover_runtime {
        if env::var("ATTELIER_TEE_PROVIDER").as_deref() == Ok("hippius-app") {
            worker.recover_app_runtime(&control)?;
        } else {
            worker.recover_new_runtime(&control)?;
        }
    }
    let renew_cadence_ms = keepalive_interval.as_millis() as i64;
    let now = attelier_api_miner::now_ms();
    if !offers.is_empty() && now >= *renew_offers_at {
        let published_at = publish_offers(
            &control,
            attestation_expires_at,
            offers,
            default_provider.as_deref(),
            &enabled_providers,
            &worker.provider,
        )?;
        *renew_offers_at = published_at + renew_cadence_ms;
    }
    let next_renew_at = AtomicI64::new(*renew_offers_at);
    let pause_flag = root.join("pause.flag");
    let claimed = worker.run_concurrent_with_keepalive(
        &control,
        max_concurrency,
        keepalive_interval,
        || {
            if !offers.is_empty() && !pause_flag.exists() {
                let published_at = publish_offers(
                    &control,
                    attestation_expires_at,
                    offers,
                    default_provider.as_deref(),
                    &enabled_providers,
                    &worker.provider,
                )?;
                next_renew_at.store(published_at + renew_cadence_ms, Ordering::SeqCst);
                Ok(())
            } else {
                control.heartbeat().map(|_| ())
            }
        },
    )?;
    *renew_offers_at = next_renew_at.load(Ordering::SeqCst);
    println!("claimed={}", claimed > 0);
    if max_concurrency > 1 {
        println!("claimed_count={claimed}");
    }
    Ok(())
}

fn direct_provider_from_env() -> Result<DirectProvider, Box<dyn std::error::Error>> {
    if let Ok(raw) = env::var("ATTELIER_PROVIDERS") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if trimmed.eq_ignore_ascii_case("auto") {
                return Ok(DirectProvider::from_env_auto()?);
            }
            let list: Vec<String> = trimmed
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
            return Ok(DirectProvider::from_env_providers(&list)?);
        }
    }
    if let Ok(single) = env::var("ATTELIER_PROVIDER") {
        let trimmed = single.trim();
        if !trimmed.is_empty() {
            return Ok(DirectProvider::from_env(trimmed)?);
        }
    }
    Ok(DirectProvider::from_env_auto()?)
}

const DEFAULT_KEEPALIVE_INTERVAL_SECS: u64 = 45;

fn parse_keepalive_interval_secs(
    raw: Option<&str>,
) -> Result<Duration, Box<dyn std::error::Error>> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(value) => {
            let secs: u64 = value
                .parse()
                .map_err(|_| "invalid ATTELIER_KEEPALIVE_INTERVAL_SECS")?;
            // Must stay strictly below the gateway's 120s ApiMinerPool.active() TTL.
            if !(5..=90).contains(&secs) {
                return Err("ATTELIER_KEEPALIVE_INTERVAL_SECS must be between 5 and 90".into());
            }
            Ok(Duration::from_secs(secs))
        }
        None => Ok(Duration::from_secs(DEFAULT_KEEPALIVE_INTERVAL_SECS)),
    }
}

fn keepalive_interval_from_env() -> Result<Duration, Box<dyn std::error::Error>> {
    let raw = env::var("ATTELIER_KEEPALIVE_INTERVAL_SECS").ok();
    parse_keepalive_interval_secs(raw.as_deref())
}

fn max_concurrency_from_env() -> Result<usize, Box<dyn std::error::Error>> {
    match env::var("ATTELIER_MAX_CONCURRENCY") {
        Ok(raw) if !raw.trim().is_empty() => {
            let value: usize = raw
                .trim()
                .parse()
                .map_err(|_| "invalid ATTELIER_MAX_CONCURRENCY")?;
            if !(1..=32).contains(&value) {
                return Err("ATTELIER_MAX_CONCURRENCY must be between 1 and 32".into());
            }
            Ok(value)
        }
        _ => Ok(1),
    }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Offer {
    #[serde(default)]
    provider: Option<String>,
    model: String,
    modality: String,
    #[serde(default)]
    quote_microusd: Option<u64>,
    #[serde(default)]
    quote_microusd_per_second: Option<u64>,
    #[serde(default)]
    quotes_by_duration: Option<std::collections::BTreeMap<String, u64>>,
}

const MAX_JS_SAFE_INT: u64 = 9_007_199_254_740_991;

fn offers_from_config(raw: &str) -> Result<Vec<Offer>, Box<dyn std::error::Error>> {
    if raw.trim().is_empty() {
        return Ok(vec![]);
    }
    let offers: Vec<Offer> = serde_json::from_str(raw)?;
    let mut seen = std::collections::HashSet::new();
    for offer in &offers {
        let flat_ok = offer
            .quote_microusd
            .is_some_and(|v| (1..=MAX_JS_SAFE_INT).contains(&v));
        let per_sec_ok = offer
            .quote_microusd_per_second
            .is_some_and(|v| (1..=MAX_JS_SAFE_INT).contains(&v));
        let by_dur_ok = offer.quotes_by_duration.as_ref().is_some_and(|map| {
            !map.is_empty()
                && map.len() <= 30
                && map.iter().all(|(k, v)| {
                    k.parse::<u8>()
                        .is_ok_and(|d| (1..=30).contains(&d) && k == &d.to_string())
                        && (1..=MAX_JS_SAFE_INT).contains(v)
                })
        });
        if offer
            .provider
            .as_deref()
            .is_some_and(|p| p.trim().is_empty() || p.len() > 32)
            || offer.model.is_empty()
            || offer.model.len() > 160
            || !matches!(
                offer.modality.as_str(),
                "text-to-video" | "image-to-video" | "text-to-image" | "image-to-image"
            )
            || (offer.quote_microusd.is_some() && !flat_ok)
            || (offer.quote_microusd_per_second.is_some() && !per_sec_ok)
            || (offer.quotes_by_duration.is_some() && !by_dur_ok)
            || !(flat_ok || per_sec_ok || by_dur_ok)
            || !seen.insert((
                offer.provider.as_deref().unwrap_or(""),
                &offer.model,
                &offer.modality,
            ))
        {
            return Err("invalid or duplicate miner offer".into());
        }
    }
    Ok(offers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offers_from_config_accepts_duration_aware_and_flat_offers() {
        let parsed = offers_from_config(
            r#"[
              {"model":"dreamina-seedance-2-5-260628","modality":"text-to-video","quoteMicrousdPerSecond":20000,"quotesByDuration":{"5":95000,"10":180000}},
              {"model":"dreamina-seedance-2-5-260628","modality":"image-to-video","quoteMicrousd":100000},
              {"model":"fal-ai/nano-banana-pro","modality":"text-to-image","quoteMicrousd":90000},
              {"model":"fal-ai/nano-banana-pro/edit","modality":"image-to-image","quoteMicrousd":95000}
            ]"#,
        )
        .unwrap();
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].quote_microusd_per_second, Some(20_000));
        assert_eq!(
            parsed[0]
                .quotes_by_duration
                .as_ref()
                .and_then(|m| m.get("5"))
                .copied(),
            Some(95_000)
        );
        assert_eq!(parsed[1].quote_microusd, Some(100_000));
    }

    #[test]
    fn offers_from_config_rejects_empty_or_invalid_duration_keys() {
        assert!(offers_from_config(
            r#"[{"model":"dreamina-seedance-2-5-260628","modality":"text-to-video"}]"#
        )
        .is_err());
        assert!(offers_from_config(
            r#"[{"model":"dreamina-seedance-2-5-260628","modality":"text-to-video","quotesByDuration":{"05":95000}}]"#
        )
        .is_err());
    }

    #[test]
    fn keepalive_interval_defaults_below_gateway_ttl_and_validates_bounds() {
        assert_eq!(
            parse_keepalive_interval_secs(None).unwrap(),
            Duration::from_secs(45)
        );
        assert_eq!(
            parse_keepalive_interval_secs(Some("30")).unwrap(),
            Duration::from_secs(30)
        );
        assert!(parse_keepalive_interval_secs(Some("4")).is_err());
        assert!(parse_keepalive_interval_secs(Some("91")).is_err());
        assert!(parse_keepalive_interval_secs(Some("abc")).is_err());
    }
}

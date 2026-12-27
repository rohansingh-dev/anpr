//! What the server does by itself while it runs: counting usage, ending quiet live cameras,
//! deleting old data and making backups.

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;

use crate::state::AppState;
use crate::{admin, cameras};

type S = Arc<AppState>;

const HOUR: Duration = Duration::from_secs(3600);
const MINUTE: Duration = Duration::from_secs(60);

pub fn start(state: &S, stop: &watch::Receiver<bool>) {
    every(state, stop, "usage counters", Duration::from_secs(5), |s| s.directory.save_usage());
    every(state, stop, "event numbers", Duration::from_secs(5), |s| s.store.note_numbers());
    every(state, stop, "camera check", MINUTE, |s| {
        cameras::stop_closed(s);
        Ok(())
    });
    every(state, stop, "clean-up", HOUR, |s| {
        let report = s.store.run_retention_by_timer()?;
        tracing::debug!("clean-up: {report}");
        Ok(())
    });
    every(state, stop, "automatic backup", MINUTE, backup_if_due);

    let (state, mut stop) = (state.clone(), stop.clone());
    tokio::spawn(async move {
        while !stopped_within(&mut stop, Duration::from_secs(5)).await {
            state.live.end_idle(&state).await;
        }
    });
}

async fn stopped_within(stop: &mut watch::Receiver<bool>, pause: Duration) -> bool {
    tokio::time::timeout(pause, stop.wait_for(|s| *s)).await.is_ok()
}

/// Runs `work` now and then again after each `pause`. After a failure it waits longer, so
/// that a full disk does not fill the log as well.
fn every(state: &S, stop: &watch::Receiver<bool>, name: &'static str, pause: Duration, work: fn(&S) -> anyhow::Result<()>) {
    let (state, mut stop) = (state.clone(), stop.clone());
    tokio::spawn(async move {
        loop {
            let st = state.clone();
            let pause = match tokio::task::spawn_blocking(move || work(&st)).await {
                Ok(Ok(())) => pause,
                Ok(Err(e)) => {
                    tracing::error!("{name} failed: {e:#}");
                    (pause * 30).clamp(pause, HOUR)
                }
                Err(_) => pause,
            };
            if stopped_within(&mut stop, pause).await {
                break;
            }
        }
    });
}

/// Whether the next automatic backup should be made. Backups from the future (the clock
/// was wrong) do not count.
fn is_due(automatic: impl Iterator<Item = i64>, every_hours: u32, now: i64) -> bool {
    let last = automatic.filter(|t| *t <= now).max();
    every_hours > 0 && last.is_none_or(|t| now - t >= i64::from(every_hours) * 3_600_000)
}

fn backup_if_due(state: &S) -> anyhow::Result<()> {
    let s = *state.settings.read();
    if s.backup_every_hours == 0 {
        return Ok(());
    }
    let made = state.store.backup_list()?;
    if !is_due(made.iter().filter(|b| b.automatic).map(|b| b.created_ms), s.backup_every_hours, chrono::Utc::now().timestamp_millis()) {
        return Ok(());
    }
    // Somebody is working on the database: a minute later is early enough.
    let Ok(_turn) = state.database_work.try_lock() else { return Ok(()) };
    admin::room_for_backup(state)?;
    let backup = state.store.backup_create(true)?;
    let removed = if s.backup_keep > 0 { state.store.backup_prune(s.backup_keep as usize)? } else { 0 };
    tracing::info!(name = %backup.name, bytes = backup.bytes, older_removed = removed, "automatic database backup made");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn when_a_backup_is_due() {
        let (now, hour) = (1_798_000_000_000i64, 3_600_000i64);
        assert!(is_due([].into_iter(), 24, now));
        assert!(!is_due([].into_iter(), 0, now), "switched off");
        assert!(!is_due([now - 30 * hour, now - 23 * hour].into_iter(), 24, now));
        assert!(is_due([now - 30 * hour, now - 24 * hour].into_iter(), 24, now));
        assert!(is_due([now + 900 * hour, now - 25 * hour].into_iter(), 24, now), "the clock was wrong once");
    }
}

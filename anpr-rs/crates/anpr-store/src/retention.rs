//! Retention: age-based deletion of events, their evidence and finished webhook
//! deliveries, then a size cap on the evidence tree (oldest files first, of whoever uses
//! the most space).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use chrono::NaiveDate;
use rusqlite::params;
use serde_json::{Value, json};

use crate::evidence::{camera_dir_name, day_end_ms, evidence_file_ts, is_temp_name, parse_day};
use crate::events::cameras_with_prefix;
use crate::store::{Store, now_ms, to_u64};

/// One day in milliseconds.
const DAY_MS: i64 = 86_400_000;
/// Events deleted per statement (keeps each lock hold short).
const DELETE_BATCH: i64 = 500;
/// Files younger than this may belong to an event that is being stored at this moment;
/// temporary ones that are older are leftovers of interrupted writes.
const NEW_FILE_AGE: Duration = Duration::from_secs(3600);
/// Delivered webhook deliveries are kept this long after they were queued (to answer
/// "was it sent?"), and never longer than the events themselves.
const DELIVERED_KEEP_MS: i64 = 7 * DAY_MS;
/// Dead-lettered deliveries (which keep their body) are kept this long after they were
/// queued, and never longer than the events themselves.
const DEAD_KEEP_MS: i64 = 30 * DAY_MS;
/// Free database pages handed back to the file system per lock hold.
const VACUUM_PAGES_PER_STEP: i64 = 1_024;
/// So long after a restore the regular clean-up leaves old events alone.
const REST_AFTER_RESTORE_MS: i64 = DAY_MS;

/// Counters of one retention run.
#[derive(Debug, Default)]
struct Report {
    events_deleted: u64,
    outbox_deleted: u64,
    files_deleted: u64,
    bytes_freed: u64,
    dirs_removed: u64,
    temp_files_removed: u64,
    missing_files: u64,
    errors: u64,
    cap_bytes_before: u64,
    cap_files_deleted: u64,
    events_updated: u64,
    evidence_bytes: u64,
}

impl Report {
    fn deleted(&mut self, bytes: u64) {
        self.files_deleted += 1;
        self.bytes_freed += bytes;
    }
}

/// A `<camera>/<YYYYMMDD>` evidence folder and its regular files.
#[derive(Debug)]
struct DayDir {
    date: NaiveDate,
    camera: String,
    day: String,
    path: PathBuf,
    files: Vec<FileEntry>,
}

#[derive(Debug)]
struct FileEntry {
    name: String,
    path: PathBuf,
    size: u64,
    modified: Option<SystemTime>,
}

impl DayDir {
    /// Who the pictures belong to: the company whose id stands in front of the first dot of
    /// the camera name, else the operator (empty). `None`: the companies are not known, and
    /// everything before a dot counts as one.
    fn owner(&self, companies: Option<&HashSet<String>>) -> &str {
        let first = self.camera.split_once('.').map_or("", |(owner, _)| owner);
        if companies.is_some_and(|all| !all.contains(first)) { "" } else { first }
    }

    /// Path of a file as events name it.
    fn relative(&self, f: &FileEntry) -> String {
        format!("{}/{}/{}", self.camera, self.day, f.name)
    }
}

impl FileEntry {
    /// An in-progress write that may still complete.
    fn is_fresh_temp(&self, now: SystemTime) -> bool {
        is_temp_name(&self.name)
            && self
                .modified
                .and_then(|m| now.duration_since(m).ok())
                .is_none_or(|age| age < NEW_FILE_AGE)
    }

    /// Written a short time ago, whatever its day folder says (an old recording).
    fn is_new(&self, now: SystemTime) -> bool {
        self.modified.and_then(|m| now.duration_since(m).ok()).is_some_and(|age| age < NEW_FILE_AGE)
    }
}

impl Store {
    /// Applies the retention policy and returns a JSON report, which
    /// [`database_info`](Self::database_info) shows until the next run. The limits are
    /// those of [`set_retention`](Self::set_retention), at first the configured ones.
    ///
    /// 1. When `retention_days > 0`: events that were both seen (`ts_ms`) and stored
    ///    (`created_ms`) before the cutoff are deleted together with the evidence files they
    ///    reference, and day folders lying entirely before the cutoff are emptied and
    ///    removed (this also catches files no event references, once they are an hour old).
    ///    Vehicles of an old recording that was analysed today are therefore kept as long as
    ///    all others.
    /// 2. Finished webhook deliveries are deleted 7 days (`delivered`) or 30 days (`dead`)
    ///    after they were queued, or at the event cutoff when that comes first. This
    ///    applies even when `retention_days` is `0`, so the outbox never grows without
    ///    bound; pending deliveries are never deleted.
    /// 3. Temporary files left by interrupted writes (older than one hour) are removed.
    /// 4. When `max_evidence_gb > 0` and the evidence tree is larger: files are deleted
    ///    oldest day first and, within a day, oldest time first (across cameras) until the
    ///    total fits; events that referenced a deleted file get that image path cleared.
    ///    Event rows themselves are kept. The companies and the operator (all other
    ///    cameras) share the space: only those that use more than an equal share lose
    ///    files, so nobody can push out the pictures of the others.
    /// 5. When rows were deleted, freed database pages are handed back to the file system
    ///    a slice at a time, so event ingestion never waits long.
    ///
    /// Only `<camera>/<YYYYMMDD>/<file>` entries are ever touched; anything else in the
    /// evidence directory is left alone, and symlinks are not followed. Runs never overlap:
    /// a call made while another is running returns `{"skipped": true, ...}`. An error in the
    /// database does not keep the pictures from being tidied up, else a damaged one would
    /// fill the disk; it is returned at the end.
    ///
    /// Report keys: `ran_at_ms`, `duration_ms`, `retention_days`, `cutoff_ms`,
    /// `events_deleted`, `outbox_deleted`, `files_deleted`, `bytes_freed`, `dirs_removed`,
    /// `temp_files_removed`, `missing_files`, `errors` (files that could not be deleted),
    /// `evidence_bytes` (size after the run) and `size_cap {max_bytes, bytes_before,
    /// files_deleted, events_updated, over_cap}`.
    pub fn run_retention(&self) -> anyhow::Result<Value> {
        self.clean_up(None)
    }

    /// [`run_retention`](Self::run_retention) for a timer. For a day after a restore it
    /// deletes nothing because of its age: a restored backup can be older than the limit, and
    /// a restore that is undone must find its pictures.
    pub fn run_retention_by_timer(&self) -> anyhow::Result<Value> {
        let resting = self.restored_ms()?.is_some_and(|t| (0..REST_AFTER_RESTORE_MS).contains(&(now_ms() - t)));
        self.clean_up(resting.then_some(0))
    }

    /// One retention run; `days` replaces the age limit for this run.
    pub(crate) fn clean_up(&self, days: Option<u32>) -> anyhow::Result<Value> {
        let Some(_running) = self.retention_lock.try_lock() else {
            return Ok(json!({"skipped": true, "reason": "retention is already running"}));
        };
        let started = Instant::now();
        let now = now_ms();
        let mut rep = Report::default();
        let limits = *self.retention.read();
        let retention_days = days.unwrap_or(limits.days);
        let cutoff = (retention_days > 0)
            .then(|| now.saturating_sub(i64::from(retention_days).saturating_mul(DAY_MS)));

        let events = cutoff.map_or(Ok(()), |cutoff| self.purge_old_events(cutoff, &mut rep));
        let deliveries = self.purge_finished_deliveries(now, cutoff).map(|n| rep.outbox_deleted = n);
        let mut trouble = events.and(deliveries);
        let mut days = self.scan_evidence();
        remove_stale_temp_files(&mut days, &mut rep);
        // Only with certainty about which pictures are still needed.
        if let (Some(cutoff), Ok(())) = (cutoff, &trouble) {
            trouble = self.pictures_before(cutoff).map(|needed| purge_expired_day_dirs(&mut days, cutoff, &needed, &mut rep));
        }
        let cap = max_evidence_bytes(limits.max_evidence_gb);
        trouble = trouble.and(self.enforce_size_cap(&days, cap, &mut rep));
        if trouble.is_ok() && rep.events_deleted + rep.outbox_deleted > 0 {
            self.compact();
        }

        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let over_cap = cap.is_some_and(|c| rep.evidence_bytes > c);
        if rep.events_deleted + rep.files_deleted + rep.outbox_deleted + rep.dirs_removed > 0 || rep.errors > 0 {
            tracing::info!(
                events = rep.events_deleted,
                files = rep.files_deleted,
                bytes = rep.bytes_freed,
                deliveries = rep.outbox_deleted,
                errors = rep.errors,
                evidence_bytes = rep.evidence_bytes,
                duration_ms,
                "retention run finished"
            );
        }
        if over_cap {
            tracing::warn!(
                evidence_bytes = rep.evidence_bytes,
                cap_bytes = cap,
                "evidence is still above max_evidence_gb (files could not be deleted)"
            );
        }
        let mut report = json!({
            "ran_at_ms": now,
            "duration_ms": duration_ms,
            "retention_days": retention_days,
            "cutoff_ms": cutoff,
            "events_deleted": rep.events_deleted,
            "outbox_deleted": rep.outbox_deleted,
            "files_deleted": rep.files_deleted,
            "bytes_freed": rep.bytes_freed,
            "dirs_removed": rep.dirs_removed,
            "temp_files_removed": rep.temp_files_removed,
            "missing_files": rep.missing_files,
            "errors": rep.errors,
            "evidence_bytes": rep.evidence_bytes,
            "size_cap": {
                "max_bytes": cap,
                "bytes_before": rep.cap_bytes_before,
                "files_deleted": rep.cap_files_deleted,
                "events_updated": rep.events_updated,
                "over_cap": over_cap,
            },
        });
        if let Err(e) = &trouble {
            report["error"] = json!(format!("{e:#}"));
        }
        *self.last_cleanup.lock() = Some(report.clone());
        trouble.map(|()| report)
    }

    /// Deletes the events of the cameras starting with `prefix` that are stored now, in
    /// batches, and the pictures in the folders of these cameras, also those no event has
    /// referred to. Returns `(events, files, files that could not be deleted)`.
    pub(crate) fn purge_events_of(&self, prefix: &str) -> anyhow::Result<(u64, u64, u64)> {
        let mut rep = Report::default();
        let (cameras, newest) = self.read(|conn| {
            let newest: Option<i64> = conn.query_row("SELECT MAX(seq) FROM events", [], |r| r.get(0))?;
            Ok((cameras_with_prefix(conn, prefix)?, newest.unwrap_or(0)))
        })?;
        for camera in &cameras {
            let folder = camera_dir_name(camera);
            loop {
                let rows: Vec<[Option<String>; 4]> = {
                    let conn = self.conn.lock();
                    let mut st = conn.prepare_cached(
                        "DELETE FROM events WHERE seq IN \
                         (SELECT seq FROM events INDEXED BY idx_events_camera_seq \
                          WHERE camera_id = ?1 AND seq <= ?2 ORDER BY seq LIMIT ?3) \
                         RETURNING full_image, annotated_image, plate_image, vehicle_image",
                    )?;
                    let mapped = st.query_map(params![camera, newest, DELETE_BATCH], |r| {
                        Ok([r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?])
                    })?;
                    mapped.collect::<rusqlite::Result<Vec<_>>>()?
                };
                let batch = rows.len();
                rep.events_deleted += to_u64(batch);
                let paths: BTreeSet<String> = rows.into_iter().flatten().flatten().collect();
                // An event may name any picture; one in the folder of another camera is not
                // this camera's to delete.
                for rel in paths.iter().filter(|rel| rel.split(['/', '\\']).next() == Some(folder.as_str())) {
                    self.delete_evidence_file(rel, &mut rep);
                }
                if i64::try_from(batch).unwrap_or(i64::MAX) < DELETE_BATCH {
                    break;
                }
                std::thread::yield_now();
            }
        }
        // Whatever could not be deleted above is in these folders and tried once more.
        rep.errors = 0;
        let mine = |name: &str| cameras.iter().any(|c| camera_dir_name(c) == name) || (!prefix.is_empty() && name.starts_with(prefix));
        for (camera, path) in subdirs(&self.evidence_root).into_iter().filter(|(name, _)| mine(name)) {
            for (day, path) in subdirs(&path) {
                let Some(date) = parse_day(&day) else { continue };
                for f in list_files(&path) {
                    let used = match evidence_file_ts(date, &f.name) {
                        Some(ts) => self.is_named_by_event(ts, &f.name)?,
                        None => false,
                    };
                    if !used {
                        self.delete_evidence_file(&format!("{camera}/{day}/{}", f.name), &mut rep);
                    }
                }
                let _ = fs::remove_dir(path);
            }
            // Only folders that are empty now can be removed.
            let _ = fs::remove_dir(path);
        }
        if rep.events_deleted > 0 {
            self.compact();
        }
        Ok((rep.events_deleted, rep.files_deleted, rep.errors))
    }

    /// Whether an event names this picture, in whatever folder: Windows has only one for the
    /// cameras `acme.gate` and `ACME.gate`.
    fn is_named_by_event(&self, ts_ms: i64, file: &str) -> anyhow::Result<bool> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(
                "SELECT EXISTS (SELECT 1 FROM events WHERE ts_ms = ?1 AND ?2 IN ( \
                 substr(full_image, -length(?2)), substr(annotated_image, -length(?2)), \
                 substr(plate_image, -length(?2)), substr(vehicle_image, -length(?2))))",
            )?;
            Ok(st.query_row(params![ts_ms, file], |r| r.get(0))?)
        })
    }

    /// Pictures of the events that are kept although they were seen before `cutoff`.
    fn pictures_before(&self, cutoff: i64) -> anyhow::Result<HashSet<String>> {
        self.read(|conn| {
            let mut st = conn.prepare_cached(
                "SELECT full_image, annotated_image, plate_image, vehicle_image FROM events WHERE ts_ms < ?1",
            )?;
            let mut rows = st.query([cutoff])?;
            let mut paths = HashSet::new();
            while let Some(row) = rows.next()? {
                for i in 0..4 {
                    paths.extend(row.get::<_, Option<String>>(i)?.map(|p| p.replace('\\', "/")));
                }
            }
            Ok(paths)
        })
    }

    /// Deletes events older than `cutoff` in batches, then the files they referenced.
    fn purge_old_events(&self, cutoff: i64, rep: &mut Report) -> anyhow::Result<()> {
        loop {
            let rows: Vec<[Option<String>; 4]> = {
                let conn = self.conn.lock();
                let mut st = conn.prepare_cached(
                    "DELETE FROM events WHERE seq IN \
                     (SELECT seq FROM events WHERE ts_ms < ?1 AND created_ms < ?1 ORDER BY ts_ms LIMIT ?2) \
                     RETURNING full_image, annotated_image, plate_image, vehicle_image",
                )?;
                let mapped = st.query_map(params![cutoff, DELETE_BATCH], |r| {
                    Ok([r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?])
                })?;
                mapped.collect::<rusqlite::Result<Vec<_>>>()?
            };
            let batch = rows.len();
            rep.events_deleted += to_u64(batch);
            // Several events of one scene can share a file.
            let paths: BTreeSet<String> = rows.into_iter().flatten().flatten().collect();
            for rel in &paths {
                self.delete_evidence_file(rel, rep);
            }
            if i64::try_from(batch).unwrap_or(i64::MAX) < DELETE_BATCH {
                return Ok(());
            }
        }
    }

    /// Deletes one evidence file referenced by a deleted event (validated path only).
    fn delete_evidence_file(&self, rel: &str, rep: &mut Report) {
        let Some(path) = self.evidence_path(rel) else {
            rep.missing_files += 1;
            return;
        };
        let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        match fs::remove_file(&path) {
            Ok(()) => rep.deleted(size),
            Err(e) if e.kind() == io::ErrorKind::NotFound => rep.missing_files += 1,
            Err(e) => {
                rep.errors += 1;
                tracing::warn!(path = %path.display(), error = %e, "could not delete evidence file");
            }
        }
    }

    /// Deletes finished webhook deliveries past their own retention (see
    /// [`Store::run_retention`]); `event_cutoff` shortens it when events expire sooner.
    fn purge_finished_deliveries(&self, now: i64, event_cutoff: Option<i64>) -> anyhow::Result<u64> {
        let before = |keep_ms: i64| {
            let own = now.saturating_sub(keep_ms);
            event_cutoff.map_or(own, |cutoff| cutoff.max(own))
        };
        self.outbox_purge_finished(before(DELIVERED_KEEP_MS), before(DEAD_KEEP_MS))
    }

    /// Lists `<camera>/<YYYYMMDD>` folders and their regular files (no symlinks followed).
    fn scan_evidence(&self) -> Vec<DayDir> {
        let mut out = Vec::new();
        for (camera, camera_path) in subdirs(&self.evidence_root) {
            for (day, path) in subdirs(&camera_path) {
                let Some(date) = parse_day(&day) else { continue };
                let files = list_files(&path);
                out.push(DayDir { date, camera: camera.clone(), day, path, files });
            }
        }
        out
    }

    /// Deletes the oldest files until the tree is at most `cap` bytes, only of owners that
    /// use more than their share of it.
    fn enforce_size_cap(&self, days: &[DayDir], cap: Option<u64>, rep: &mut Report) -> anyhow::Result<()> {
        let companies = self.company_list().ok().map(|all| all.into_iter().map(|c| c.id).collect::<HashSet<_>>());
        let companies = companies.as_ref();
        let mut result = Ok(());
        let mut used: BTreeMap<&str, u64> = BTreeMap::new();
        for d in days {
            *used.entry(d.owner(companies)).or_default() += d.files.iter().map(|f| f.size).sum::<u64>();
        }
        let mut total: u64 = used.values().sum();
        rep.cap_bytes_before = total;
        rep.evidence_bytes = total;
        let Some(cap) = cap else { return Ok(()) };
        if total <= cap {
            return Ok(());
        }
        let share = equal_share(used.values().copied(), cap);
        let mut by_date: BTreeMap<NaiveDate, Vec<&DayDir>> = BTreeMap::new();
        for d in days {
            by_date.entry(d.date).or_default().push(d);
        }
        let now = SystemTime::now();
        for (date, dirs) in by_date {
            if total <= cap {
                break;
            }
            let mut files: Vec<(&DayDir, &FileEntry)> =
                dirs.iter().flat_map(|d| d.files.iter().map(move |f| (*d, f))).collect();
            // File names start with HHMMSSmmm, so name order is time order within a day.
            files.sort_by(|a, b| a.1.name.cmp(&b.1.name).then_with(|| a.0.camera.cmp(&b.0.camera)));
            let mut cleared: Vec<(String, i64)> = Vec::new();
            for (dir, f) in files {
                if total <= cap {
                    break;
                }
                let Some(used) = used.get_mut(dir.owner(companies)).filter(|u| **u > share) else { continue };
                if f.is_fresh_temp(now) {
                    continue;
                }
                match fs::remove_file(&f.path) {
                    Ok(()) => {
                        rep.deleted(f.size);
                        rep.cap_files_deleted += 1;
                        if let Some(ts) = evidence_file_ts(date, &f.name) {
                            cleared.push((dir.relative(f), ts));
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => {
                        rep.errors += 1;
                        tracing::warn!(path = %f.path.display(), error = %e, "could not delete evidence file");
                        continue;
                    }
                }
                total = total.saturating_sub(f.size);
                *used = used.saturating_sub(f.size);
            }
            for d in &dirs {
                // Succeeds only when the folder is now empty.
                if fs::remove_dir(&d.path).is_ok() {
                    rep.dirs_removed += 1;
                }
            }
            result = result.and(self.clear_image_refs(&cleared).map(|n| rep.events_updated += n));
        }
        rep.evidence_bytes = total;
        result
    }

    /// Clears event image columns that point at deleted files. `refs` holds
    /// `(relative path, event timestamp)`; the timestamp (encoded in the file name) makes
    /// each update an index lookup.
    fn clear_image_refs(&self, refs: &[(String, i64)]) -> anyhow::Result<u64> {
        if refs.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        let mut changed = 0;
        {
            let mut st = tx.prepare_cached(
                "UPDATE events SET full_image = NULLIF(full_image, ?1), \
                 annotated_image = NULLIF(annotated_image, ?1), plate_image = NULLIF(plate_image, ?1), \
                 vehicle_image = NULLIF(vehicle_image, ?1) \
                 WHERE ts_ms = ?2 AND (full_image = ?1 OR annotated_image = ?1 OR plate_image = ?1 \
                 OR vehicle_image = ?1)",
            )?;
            for (rel, ts) in refs {
                changed += st.execute(params![rel, ts])?;
            }
        }
        tx.commit()?;
        Ok(to_u64(changed))
    }

    /// Returns freed database pages to the file system, [`VACUUM_PAGES_PER_STEP`] pages
    /// per lock hold so writers get the connection in between, then refreshes planner
    /// statistics. Stops when no free pages remain or a step makes no progress (a
    /// database created without incremental auto-vacuum).
    fn compact(&self) {
        if let Err(e) = self.free_unused_pages() {
            tracing::debug!(error = %e, "database compaction skipped");
            return;
        }
        if let Err(e) = self.conn.lock().execute_batch("PRAGMA optimize;") {
            tracing::debug!(error = %e, "database statistics refresh skipped");
        }
    }

    /// The first half of [`compact`](Self::compact).
    pub(crate) fn free_unused_pages(&self) -> rusqlite::Result<()> {
        let step = |conn: &rusqlite::Connection| -> rusqlite::Result<(i64, i64)> {
            let before: i64 = conn.query_row("PRAGMA freelist_count", [], |r| r.get(0))?;
            if before > 0 {
                // incremental_vacuum frees one page per result row: step it to completion.
                let mut st = conn.prepare(&format!("PRAGMA incremental_vacuum({VACUUM_PAGES_PER_STEP})"))?;
                let mut rows = st.query([])?;
                while rows.next()?.is_some() {}
            }
            let after: i64 = conn.query_row("PRAGMA freelist_count", [], |r| r.get(0))?;
            Ok((before, after))
        };
        loop {
            // Bound first so the connection is unlocked before yielding to other writers.
            let (before, after) = step(&self.conn.lock())?;
            if after == 0 || after >= before {
                return Ok(());
            }
            std::thread::yield_now();
        }
    }
}

/// Removes temporary files of interrupted writes (older than [`NEW_FILE_AGE`]).
fn remove_stale_temp_files(days: &mut [DayDir], rep: &mut Report) {
    let now = SystemTime::now();
    for d in days.iter_mut() {
        d.files.retain(|f| {
            if !is_temp_name(&f.name) || f.is_fresh_temp(now) {
                return true;
            }
            match fs::remove_file(&f.path) {
                Ok(()) => {
                    rep.temp_files_removed += 1;
                    rep.deleted(f.size);
                    false
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                Err(_) => {
                    rep.errors += 1;
                    true
                }
            }
        });
    }
}

/// Bytes each owner may keep so that all of them together use at most `cap`: whoever uses
/// less than an equal share keeps everything, and the others divide the rest.
fn equal_share(used: impl Iterator<Item = u64>, cap: u64) -> u64 {
    let mut used: Vec<u64> = used.collect();
    used.sort_unstable();
    let mut rest = cap;
    for (i, u) in used.iter().enumerate() {
        let share = rest / to_u64(used.len() - i);
        if *u > share {
            return share;
        }
        rest -= u;
    }
    u64::MAX
}

/// Empties and removes day folders that end at or before `cutoff`. New files and those in
/// `needed` (paths as events name them) stay.
fn purge_expired_day_dirs(days: &mut Vec<DayDir>, cutoff: i64, needed: &HashSet<String>, rep: &mut Report) {
    let now = SystemTime::now();
    days.retain_mut(|d| {
        if day_end_ms(d.date).is_none_or(|end| end > cutoff) {
            return true;
        }
        let mut files = std::mem::take(&mut d.files);
        files.retain(|f| {
            if f.is_new(now) || needed.contains(&d.relative(f)) {
                return true;
            }
            match fs::remove_file(&f.path) {
                Ok(()) => {
                    rep.deleted(f.size);
                    false
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                Err(e) => {
                    rep.errors += 1;
                    tracing::warn!(path = %f.path.display(), error = %e, "could not delete evidence file");
                    true
                }
            }
        });
        d.files = files;
        if d.files.is_empty() && fs::remove_dir(&d.path).is_ok() {
            rep.dirs_removed += 1;
        }
        // Keep it for the size cap only if files remain.
        !d.files.is_empty()
    });
}

/// Size cap in bytes; `None` when disabled (`<= 0` or not finite).
fn max_evidence_bytes(gb: f64) -> Option<u64> {
    // `as` saturates for out-of-range floats.
    (gb.is_finite() && gb > 0.0).then(|| (gb * 1e9) as u64)
}

/// Real (non-symlink) subdirectories with UTF-8 names.
fn subdirs(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = fs::read_dir(dir) else { return Vec::new() };
    entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| Some((e.file_name().to_str()?.to_owned(), e.path())))
        .collect()
}

/// Regular files (no symlinks) with UTF-8 names.
fn list_files(dir: &Path) -> Vec<FileEntry> {
    let Ok(entries) = fs::read_dir(dir) else { return Vec::new() };
    entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_owned();
            let meta = e.metadata().ok()?;
            Some(FileEntry { name, path: e.path(), size: meta.len(), modified: meta.modified().ok() })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_shares() {
        assert_eq!(equal_share([10, 20].into_iter(), 100), u64::MAX, "everything fits");
        assert_eq!(equal_share([10, 200].into_iter(), 100), 90, "the small one keeps all, the large one gets the rest");
        assert_eq!(equal_share([300, 200, 100].into_iter(), 90), 30);
        assert_eq!(equal_share([5, 40, 400].into_iter(), 100), 55);
        assert_eq!(equal_share([7].into_iter(), 0), 0);
        assert_eq!(equal_share([].into_iter(), 10), u64::MAX);
    }

    #[test]
    fn size_cap_is_decimal_gigabytes() {
        assert_eq!(max_evidence_bytes(50.0), Some(50_000_000_000));
        assert_eq!(max_evidence_bytes(0.000_001), Some(1_000));
        assert_eq!(max_evidence_bytes(0.0), None);
        assert_eq!(max_evidence_bytes(-1.0), None);
        assert_eq!(max_evidence_bytes(f64::NAN), None);
        assert_eq!(max_evidence_bytes(f64::INFINITY), None);
    }

    fn temp_store(retention_days: u32) -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!("anpr-store-retention-{}", uuid::Uuid::new_v4().simple()));
        let store = Store::open(crate::StoreConfig {
            db_path: dir.join("anpr.db"),
            evidence_dir: dir.join("evidence"),
            retention_days,
            max_evidence_gb: 0.0,
            backup_dir: Default::default(),
        })
        .expect("open store");
        (store, dir)
    }

    #[test]
    fn overlapping_runs_are_skipped() {
        let (store, dir) = temp_store(30);
        {
            let _running = store.retention_lock.lock();
            let report = store.run_retention().expect("report");
            assert_eq!(report, json!({"skipped": true, "reason": "retention is already running"}));
        }
        let report = store.run_retention().expect("report");
        assert!(report.get("skipped").is_none(), "{report}");
        assert_eq!(report["retention_days"], 30);
        drop(store);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn concurrent_runs_never_overlap() {
        let (store, dir) = temp_store(30);
        let store = std::sync::Arc::new(store);
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let runs: Vec<_> = (0..4)
            .map(|_| {
                let (store, barrier) = (std::sync::Arc::clone(&store), std::sync::Arc::clone(&barrier));
                std::thread::spawn(move || {
                    barrier.wait();
                    store.run_retention().map(|r| r.get("skipped").is_some())
                })
            })
            .collect();
        for run in runs {
            // Each call either ran or reported that another run was active; none failed.
            assert!(run.join().expect("thread").is_ok());
        }
        drop(store);
        let _ = fs::remove_dir_all(dir);
    }

    /// Queues one delivery per `(id, status, age in days)` and finishes it as given.
    fn seed_outbox(store: &Store, now: i64, rows: &[(&str, &str, i64)]) {
        let new: Vec<crate::outbox::NewDelivery> = rows
            .iter()
            .map(|&(id, _, age_days)| crate::outbox::NewDelivery {
                delivery_id: id.to_owned(),
                endpoint_url: "http://hooks.example".into(),
                event_kind: "plate".into(),
                camera_id: "gate1".into(),
                body: "{}".into(),
                created_ms: now - age_days * DAY_MS,
            })
            .collect();
        store.outbox_insert(&new).expect("insert");
        for due in store.outbox_due("http://hooks.example", now, 100).expect("due") {
            let status = rows.iter().find(|r| r.0 == due.delivery_id).map(|r| r.1).unwrap_or("pending");
            match status {
                "delivered" => assert!(store.outbox_mark_delivered(due.id, now, 200).expect("delivered")),
                "dead" => assert!(store.outbox_mark_failed(due.id, now, Some(500), "x", None).expect("dead")),
                _ => {}
            }
        }
    }

    fn outbox_ids(store: &Store) -> Vec<String> {
        let conn = store.conn.lock();
        let mut st = conn.prepare("SELECT delivery_id FROM webhook_outbox ORDER BY delivery_id").expect("prepare");
        st.query_map([], |r| r.get(0)).expect("query").collect::<Result<_, _>>().expect("rows")
    }

    #[test]
    fn finished_deliveries_expire_even_when_events_are_kept_forever() {
        let rows = [
            ("delivered-1d", "delivered", 1),
            ("delivered-4d", "delivered", 4),
            ("delivered-8d", "delivered", 8),
            ("dead-4d", "dead", 4),
            ("dead-8d", "dead", 8),
            ("dead-31d", "dead", 31),
            ("pending-40d", "pending", 40),
        ];
        // retention_days = 0 keeps events forever; the outbox still has its own limits.
        let (store, dir) = temp_store(0);
        seed_outbox(&store, now_ms(), &rows);
        let report = store.run_retention().expect("retention");
        assert_eq!(report["outbox_deleted"], 2, "{report}");
        assert_eq!(outbox_ids(&store), ["dead-4d", "dead-8d", "delivered-1d", "delivered-4d", "pending-40d"]);
        drop(store);
        let _ = fs::remove_dir_all(dir);

        // A 3-day event retention also bounds the outbox (payloads carry event data).
        let (store, dir) = temp_store(3);
        seed_outbox(&store, now_ms(), &rows);
        let report = store.run_retention().expect("retention");
        assert_eq!(report["outbox_deleted"], 5, "{report}");
        assert_eq!(outbox_ids(&store), ["delivered-1d", "pending-40d"]);
        drop(store);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fresh_temp_files_are_protected() {
        let now = SystemTime::now();
        let temp = |age_s: u64| FileEntry {
            name: ".x.jpg.abc.tmp".into(),
            path: PathBuf::new(),
            size: 1,
            modified: now.checked_sub(Duration::from_secs(age_s)),
        };
        assert!(temp(10).is_fresh_temp(now));
        assert!(!temp(7_200).is_fresh_temp(now));
        let plain = FileEntry { name: "x.jpg".into(), path: PathBuf::new(), size: 1, modified: None };
        assert!(!plain.is_fresh_temp(now) && !plain.is_new(now));
        assert!(temp(10).is_new(now) && !temp(7_200).is_new(now));
        let ahead = FileEntry { modified: now.checked_add(Duration::from_secs(86_400)), ..plain };
        assert!(!ahead.is_new(now), "written while the clock was wrong");
    }
}

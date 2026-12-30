//! Integration tests of looking after the database: state, check, backups, restore, settings
//! and retention changes.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anpr_store::{ApiKey, Company, EventQuery, EventRecord, SCHEMA_VERSION, Store, StoreConfig, StoreError, WatchEntry};
use common::{TempDir, config, now_ms, open, set_stored};
use serde_json::{Value, json};

const DAY: i64 = 86_400_000;

fn event(id: &str, ts_ms: i64) -> EventRecord {
    EventRecord { id: id.to_owned(), camera_id: "gate".to_owned(), ts_ms, plate_text: Some("KA05MN1234".into()), ..Default::default() }
}

fn insert(store: &Store, ids: &[&str]) {
    for id in ids {
        store.insert_event(&mut event(id, now_ms())).unwrap();
    }
}

/// Ids of all events, oldest first.
fn events(store: &Store) -> Vec<String> {
    let q = EventQuery { after_seq: Some(0), limit: 500, ..EventQuery::default() };
    store.query_events(&q).unwrap().into_iter().map(|e| e.id).collect()
}

fn is_invalid_input(e: &anyhow::Error) -> bool {
    matches!(e.downcast_ref::<StoreError>(), Some(StoreError::InvalidInput(_)))
}

fn last_restore(store: &Store) -> Value {
    store.database_info().unwrap().last_restore.expect("a restore report")
}

fn beside(cfg: &StoreConfig, suffix: &str) -> PathBuf {
    PathBuf::from(format!("{}{suffix}", cfg.db_path.display()))
}

/// Nothing of a restore is left next to the database.
fn assert_tidy(cfg: &StoreConfig) {
    let mut names: Vec<String> = fs::read_dir(cfg.db_path.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| !matches!(n.as_str(), "anpr.db" | "anpr.db-wal" | "anpr.db-shm" | "backups"))
        .collect();
    names.sort();
    assert!(names.is_empty(), "left behind: {names:?}");
}

fn overwrite_middle(path: &Path) {
    let mut bytes = fs::read(path).unwrap();
    let from = 4_096.min(bytes.len() / 2);
    bytes[from..].fill(0xA5);
    fs::write(path, bytes).unwrap();
}

#[test]
fn database_info_describes_the_database() {
    let dir = TempDir::new("info");
    let cfg = config(&dir, 30, 50.0);
    let store = Store::open(cfg.clone()).unwrap();
    let info = store.database_info().unwrap();
    assert!(info.engine.starts_with("SQLite 3."), "{}", info.engine);
    assert_eq!((info.schema_version, info.journal_mode.as_str()), (SCHEMA_VERSION, "wal"));
    assert_eq!((info.write_connections, info.read_connections, info.read_busy), (1, 4, 0));
    assert_eq!((info.first_event_ms, info.last_event_ms), (None, None));
    assert!(info.last_cleanup.is_none() && info.restore_pending.is_none() && info.last_restore.is_none());
    for path in [&info.path, &info.pictures_path, &info.backup_path] {
        assert!(Path::new(path).is_absolute() && !path.starts_with(r"\\?\"), "{path}");
    }
    assert!(info.backup_path.ends_with("backups"), "next to the database: {}", info.backup_path);

    let now = now_ms();
    for (id, ts) in [("b", now), ("a", now - 5), ("c", now - 2)] {
        store.insert_event(&mut event(id, ts)).unwrap();
    }
    store.run_retention().unwrap();
    let info = store.database_info().unwrap();
    assert_eq!((info.first_event_ms, info.last_event_ms), (Some(now - 5), Some(now)));
    let rows = |name: &str| info.tables.iter().find(|t| t.name == name).map(|t| t.rows);
    assert_eq!((rows("events"), rows("companies"), rows("settings")), (Some(3), Some(0), Some(0)));
    assert!(info.size_bytes > 0 && info.wal_bytes > 0);
    assert_eq!(info.last_cleanup.unwrap()["evidence_bytes"], 0);
    assert!(serde_json::to_value(store.database_info().unwrap()).unwrap()["tables"].is_array());
    assert!(store.check_integrity().unwrap().is_empty());
}

#[test]
fn a_database_in_memory_answers_too() {
    let dir = TempDir::new("info-memory");
    let cfg = StoreConfig { db_path: ":memory:".into(), backup_dir: dir.path().join("b"), ..config(&dir, 30, 0.0) };
    let store = Store::open(cfg).unwrap();
    insert(&store, &["e1"]);
    let info = store.database_info().unwrap();
    assert_eq!((info.path.as_str(), info.read_connections, info.wal_bytes), (":memory:", 0, 0));
    assert!(info.size_bytes > 0);
    assert!(store.check_integrity().unwrap().is_empty());
    store.optimize().unwrap();
    let backup = store.backup_create(false).unwrap();
    assert!(is_invalid_input(&store.restore_schedule(&backup.name).unwrap_err()));
    assert!(!store.restore_cancel().unwrap());
}

#[test]
fn a_damaged_database_is_reported() {
    let dir = TempDir::new("integrity");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    insert(&store, &["e1", "e2"]);
    // An index entry without its row, written behind SQLite's back.
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    conn.execute_batch(
        "PRAGMA writable_schema = ON;
         CREATE TABLE side (a); INSERT INTO side VALUES (1); CREATE INDEX side_a ON side (a);
         UPDATE sqlite_master SET rootpage = (SELECT rootpage FROM sqlite_master WHERE name = 'idx_events_ts') WHERE name = 'side_a';
         PRAGMA writable_schema = RESET;",
    )
    .unwrap();
    drop(conn);
    let found = store.check_integrity().unwrap();
    assert!(!found.is_empty());
    assert_eq!(events(&store), ["e1", "e2"], "the store keeps working");
}

#[test]
fn optimize_gives_space_back() {
    let dir = TempDir::new("optimize");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    for i in 0..1_500 {
        let mut ev = event(&format!("e{i}"), now_ms());
        ev.extra = json!({"note": "x".repeat(2_000)});
        store.insert_event(&mut ev).unwrap();
    }
    // Deleted on another connection, so nothing has tidied up yet.
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    conn.execute("DELETE FROM events WHERE seq > 10", []).unwrap();
    drop(conn);
    let before = store.database_info().unwrap();
    assert!(before.reclaimable_bytes > 1_000_000, "{}", before.reclaimable_bytes);
    let report = store.optimize().unwrap();
    let after = store.database_info().unwrap();
    assert_eq!((after.reclaimable_bytes, after.wal_bytes), (0, 0));
    assert_eq!(after.size_bytes, report.bytes_after);
    assert!(report.bytes_after + 1_000_000 < report.bytes_before, "{report:?}");
    assert_eq!(events(&store).len(), 10);
}

#[test]
fn a_backup_taken_during_writes_is_restored_by_the_next_start() {
    let dir = TempDir::new("backup-restore");
    let cfg = config(&dir, 30, 0.0);
    let store = Arc::new(Store::open(cfg.clone()).unwrap());
    let company = Company {
        id: "acme".into(),
        name: "Acme".into(),
        contact: String::new(),
        enabled: true,
        requests_per_minute: 0,
        images_per_day: 0,
        max_cameras: 0,
        allow_lan: false,
        expires_ms: None,
        created_ms: 1,
        updated_ms: 1,
    };
    let key = ApiKey {
        id: "key_1".into(),
        company_id: "acme".into(),
        name: "Main".into(),
        key_hash: "a".repeat(64),
        hint: "anpr_1...2".into(),
        created_ms: 1,
        last_used_ms: None,
    };
    store.company_insert(&company, &key).unwrap();
    store.setting_set("retention_days", &json!(12)).unwrap();
    insert(&store, &["first"]);

    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let (store, stop) = (Arc::clone(&store), Arc::clone(&stop));
        std::thread::spawn(move || {
            let mut n = 0;
            while !stop.load(Ordering::Relaxed) {
                insert(&store, &[&format!("w{n}")]);
                n += 1;
            }
            n
        })
    };
    while events(&store).len() < 50 {
        std::thread::yield_now();
    }
    let backup = store.backup_create(false).unwrap();
    let count_at_backup_end = store.database_info().unwrap().tables[0].rows;
    stop.store(true, Ordering::Relaxed);
    let written = writer.join().unwrap();
    assert!(!backup.automatic && backup.bytes > 0);
    assert_eq!(store.backup_list().unwrap().iter().map(|b| b.name.clone()).collect::<Vec<_>>(), [backup.name.clone()]);
    let path = store.backup_path(&backup.name).unwrap();
    assert_eq!(fs::metadata(&path).unwrap().len(), backup.bytes);

    // Changes after the backup: they must be gone after the restore, but saved.
    insert(&store, &["after-1", "after-2"]);
    let newest = store.query_events(&EventQuery::default()).unwrap()[0].seq;
    store.watch_add(WatchEntry {
        id: 0,
        owner: String::new(),
        plate: "KA01AA0001".into(),
        list: String::new(),
        label: None,
        notes: None,
        fuzzy: false,
        created_ms: 0,
        expires_ms: None,
    })
    .unwrap();
    store.setting_set("retention_days", &json!(99)).unwrap();
    store.company_delete("acme").unwrap();
    store.restore_schedule(&backup.name).unwrap();
    assert_eq!(store.database_info().unwrap().restore_pending.as_deref(), Some(backup.name.as_str()));
    assert!(is_invalid_input(&store.backup_delete(&backup.name).unwrap_err()), "it is needed");
    assert!(store.get_event("after-1").unwrap().is_some(), "nothing happens before the next start");
    drop(store);

    let store = Store::open(cfg.clone()).unwrap();
    let report = last_restore(&store);
    assert_eq!((&report["ok"], &report["backup"]), (&json!(true), &json!(backup.name)), "{report}");
    assert!(report["ts_ms"].is_i64() && report["message"].is_string());
    let restored = store.database_info().unwrap().tables[0].rows;
    assert!((50..=count_at_backup_end).contains(&restored), "{restored} of {written}");
    assert!(store.get_event("first").unwrap().is_some() && store.get_event("after-1").unwrap().is_none());
    assert_eq!(store.company_list().unwrap(), [company]);
    assert!(store.api_key_list().unwrap() == [key]);
    assert_eq!(store.settings().unwrap()["retention_days"], 99, "settings are not taken from the backup");
    assert!(store.watch_list().unwrap().is_empty());
    assert!(store.check_integrity().unwrap().is_empty());
    assert!(store.database_info().unwrap().restore_pending.is_none());
    assert_tidy(&cfg);
    // Event numbers go on where the replaced database stopped, so polling clients miss nothing.
    let mut next = event("next", now_ms());
    store.insert_event(&mut next).unwrap();
    assert_eq!(next.seq, newest + 1);
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    let auto_vacuum: i64 = conn.query_row("PRAGMA auto_vacuum", [], |r| r.get(0)).unwrap();
    assert_eq!(auto_vacuum, 2, "retention can still shrink the file");
    drop(conn);

    // The replaced database is a backup itself; restoring it brings everything back.
    let saved = store.backup_list().unwrap().into_iter().find(|b| b.name.ends_with("-before-restore.db")).unwrap();
    assert!(report["message"].as_str().unwrap().contains(&saved.name) && !saved.automatic);
    store.restore_schedule(&saved.name).unwrap();
    drop(store);
    let store = Store::open(cfg.clone()).unwrap();
    assert_eq!(last_restore(&store)["ok"], true);
    assert!(store.get_event("after-2").unwrap().is_some() && store.get_event("next").unwrap().is_none());
    drop(store);

    // The next start restores nothing.
    let store = Store::open(cfg).unwrap();
    assert!(store.database_info().unwrap().last_restore.is_none());
    assert!(store.get_event("after-2").unwrap().is_some());
}

#[test]
fn names_from_outside_reach_only_backups() {
    let dir = TempDir::new("backup-names");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    let backup = store.backup_create(false).unwrap();
    let folder = cfg.db_path.parent().unwrap().join("backups");
    fs::write(folder.join("notes.txt"), "x").unwrap();
    fs::create_dir(folder.join("anpr-20260101-000000.db")).unwrap();
    for name in ["../anpr.db", "..\\anpr.db", "notes.txt", "", ".", "anpr-20260101-000000.db", "anpr-20250101-000000.db"] {
        assert!(store.backup_path(name).is_none(), "{name}");
        assert!(!store.backup_delete(name).unwrap(), "{name}");
        assert!(is_invalid_input(&store.restore_schedule(name).unwrap_err()), "{name}");
    }
    let absolute = folder.join(&backup.name);
    assert!(store.backup_path(absolute.to_str().unwrap()).is_none());
    assert!(store.backup_path(&format!("../backups/{}", backup.name)).is_none());
    assert!(cfg.db_path.exists() && folder.join("notes.txt").exists());
    assert_eq!(store.backup_list().unwrap().len(), 1);
    assert!(store.backup_delete(&backup.name).unwrap());
    assert!(!store.backup_delete(&backup.name).unwrap());

    // A mark written by somebody else is checked in the same way.
    insert(&store, &["e1"]);
    drop(store);
    fs::write(beside(&cfg, ".restore"), "../anpr.db").unwrap();
    let store = Store::open(cfg.clone()).unwrap();
    assert_eq!(last_restore(&store)["ok"], false);
    assert_eq!(events(&store), ["e1"]);
    assert_tidy(&cfg);
}

#[test]
fn only_automatic_backups_are_pruned() {
    let dir = TempDir::new("backup-prune");
    let store = open(&dir, 30, 0.0);
    assert!(store.backup_list().unwrap().is_empty(), "no folder yet");
    let auto: Vec<String> = (0..4).map(|_| store.backup_create(true).unwrap().name).collect();
    let manual = store.backup_create(false).unwrap().name;
    assert!(auto.iter().all(|n| n.ends_with("-auto.db")));
    let names = || store.backup_list().unwrap().into_iter().map(|b| b.name).collect::<Vec<_>>();
    assert_eq!(names().len(), 5);
    let times: Vec<i64> = store.backup_list().unwrap().iter().map(|b| b.created_ms).collect();
    assert!(times.windows(2).all(|w| w[0] >= w[1]), "newest first");
    store.restore_schedule(&auto[0]).unwrap();
    assert_eq!(store.backup_prune(1).unwrap(), 2);
    assert!(names().contains(&auto[0]) && names().contains(&auto[3]) && names().contains(&manual));
    assert!(store.restore_cancel().unwrap());
    assert!(!store.restore_cancel().unwrap());
    assert_eq!(store.backup_prune(1).unwrap(), 1);
    assert_eq!(store.backup_prune(1).unwrap(), 0);
    assert_eq!(store.backup_prune(0).unwrap(), 1);
    assert_eq!(names(), [manual]);
}

#[test]
fn backups_from_the_future_do_not_push_out_new_ones() {
    let dir = TempDir::new("backup-future");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    let real = store.backup_create(true).unwrap();
    // The clock was years ahead for a while.
    let folder = cfg.db_path.parent().unwrap().join("backups");
    for n in 0..3 {
        fs::copy(folder.join(&real.name), folder.join(format!("anpr-20990101-00000{n}-auto.db"))).unwrap();
    }
    assert_eq!(store.backup_prune(2).unwrap(), 0);
    let newer = store.backup_create(true).unwrap();
    assert_eq!(store.backup_prune(1).unwrap(), 1);
    let names: Vec<String> = store.backup_list().unwrap().into_iter().map(|b| b.name).collect();
    assert!(names.contains(&newer.name) && !names.contains(&real.name) && names.len() == 4, "{names:?}");
}

#[test]
fn a_restore_keeps_the_settings_and_deletes_nothing_for_a_day() {
    let dir = TempDir::new("restore-settings");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    let old = now_ms() - 20 * DAY;
    let mut ev = event("e1", old);
    ev.full_image = Some(store.save_evidence("gate", old, "e1", "full", b"jpeg").unwrap());
    store.insert_event(&mut ev).unwrap();
    set_stored(&dir, "e1", old);
    store.setting_set("retention_days", &json!(7)).unwrap();
    store.setting_set("max_evidence_gb", &json!(1.5)).unwrap();
    let backup = store.backup_create(false).unwrap().name;
    // The operator allows more time, and changes the rest back to the configured value.
    store.setting_set("retention_days", &json!(60)).unwrap();
    store.setting_set("max_evidence_gb", &Value::Null).unwrap();
    store.restore_schedule(&backup).unwrap();
    drop(store);

    let store = Store::open(cfg.clone()).unwrap();
    let report = last_restore(&store);
    assert!(report["ok"] == true && report["message"].as_str().unwrap().contains("24 hours"), "{report}");
    assert_eq!(Value::Object(store.settings().unwrap()), json!({"retention_days": 60}), "those of the replaced database");
    store.set_retention(7, 0.0).unwrap();
    assert_eq!(store.run_retention_by_timer().unwrap()["events_deleted"], 0, "the restored events can be looked at");
    assert_eq!(events(&store), ["e1"]);
    // A day later.
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    assert_eq!(conn.execute("UPDATE settings SET value = value - 86400001 WHERE key = 'restored_ms'", []).unwrap(), 1);
    let report = store.run_retention_by_timer().unwrap();
    assert_eq!((&report["events_deleted"], &report["files_deleted"]), (&json!(1), &json!(1)), "{report}");
}

#[test]
fn event_numbers_go_on_when_the_database_is_replaced_by_hand() {
    let dir = TempDir::new("numbers");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    assert_eq!(store.newest_number().unwrap(), 0);
    store.note_numbers().unwrap();
    insert(&store, &["e1", "e2"]);
    let copy = store.backup_path(&store.backup_create(false).unwrap().name).unwrap();
    insert(&store, &["e3", "e4", "e5"]);
    let seen = store.newest_number().unwrap();
    assert_eq!(seen, 5);
    store.note_numbers().unwrap();
    store.note_numbers().unwrap();
    drop(store);
    let next = |id: &str, store: &Store| {
        let mut ev = event(id, now_ms());
        store.insert_event(&mut ev).unwrap();
        store.query_events(&EventQuery { after_seq: Some(seen), limit: 500, ..Default::default() }).unwrap()
    };

    // The usual way to restore by hand: move all of `anpr.db*` away, put the copy there.
    for suffix in ["", "-wal", "-shm"] {
        let _ = fs::remove_file(beside(&cfg, suffix));
    }
    fs::copy(&copy, &cfg.db_path).unwrap();
    let store = Store::open(cfg.clone()).unwrap();
    assert!(store.newest_number().unwrap() > seen);
    assert_eq!(next("new", &store).len(), 1, "a client that has seen number 5 gets it");
    let newest = store.newest_number().unwrap();
    store.note_numbers().unwrap();
    drop(store);
    let store = Store::open(cfg.clone()).unwrap();
    assert_eq!(store.newest_number().unwrap(), newest, "raised once");
    drop(store);

    // An empty database counts too, and a file with nonsense in it does no harm.
    fs::remove_file(&cfg.db_path).unwrap();
    let store = Store::open(cfg.clone()).unwrap();
    assert!(store.newest_number().unwrap() > newest);
    assert_eq!(next("again", &store).len(), 1);
    drop(store);
    fs::write(cfg.db_path.with_file_name("last-event-number"), "?").unwrap();
    let store = Store::open(cfg.clone()).unwrap();
    insert(&store, &["last"]);
    store.note_numbers().unwrap();
    let noted = fs::read_to_string(cfg.db_path.with_file_name("last-event-number")).unwrap();
    assert_eq!(noted, store.newest_number().unwrap().to_string());
}

#[test]
fn a_bad_backup_never_replaces_the_database() {
    let dir = TempDir::new("bad-backup");
    let cfg = config(&dir, 30, 0.0);
    let mut store = Store::open(cfg.clone()).unwrap();
    insert(&store, &["e1", "e2"]);
    let good = store.backup_create(false).unwrap().name;
    let folder = cfg.db_path.parent().unwrap().join("backups");
    let good_bytes = fs::read(folder.join(&good)).unwrap();
    insert(&store, &["e3"]);

    // Damaged, foreign, empty or too new: refused when it is chosen.
    let bad = "anpr-20260101-000000.db";
    let path = folder.join(bad);
    fs::write(&path, &good_bytes).unwrap();
    overwrite_middle(&path);
    assert!(is_invalid_input(&store.restore_schedule(bad).unwrap_err()));
    fs::write(&path, vec![b'x'; 10_000]).unwrap();
    assert!(is_invalid_input(&store.restore_schedule(bad).unwrap_err()));
    fs::write(&path, b"").unwrap();
    assert!(is_invalid_input(&store.restore_schedule(bad).unwrap_err()));
    fs::write(&path, &good_bytes).unwrap();
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.pragma_update(None, "user_version", SCHEMA_VERSION + 1).unwrap();
    drop(conn);
    let err = store.restore_schedule(bad).unwrap_err();
    assert!(matches!(err.downcast_ref::<StoreError>(), Some(StoreError::SchemaTooNew { .. })), "{err:#}");
    assert!(store.database_info().unwrap().restore_pending.is_none());

    // The same, but it goes bad only after it was chosen.
    type Spoil = fn(&Path);
    let spoils: [(&str, Spoil); 4] = [
        ("damaged", overwrite_middle),
        ("cut off", |p| {
            let bytes = fs::read(p).unwrap();
            fs::write(p, &bytes[..bytes.len() / 2]).unwrap();
        }),
        ("too new", |p| {
            let conn = rusqlite::Connection::open(p).unwrap();
            conn.pragma_update(None, "user_version", SCHEMA_VERSION + 1).unwrap();
        }),
        ("missing", |p| fs::remove_file(p).unwrap()),
    ];
    for (what, spoil) in spoils {
        fs::write(&path, &good_bytes).unwrap();
        store.restore_schedule(bad).unwrap();
        drop(store);
        spoil(&path);
        store = Store::open(cfg.clone()).unwrap();
        let report = last_restore(&store);
        assert_eq!((&report["ok"], &report["backup"]), (&json!(false), &json!(bad)), "{what}: {report}");
        assert_eq!(events(&store), ["e1", "e2", "e3"], "{what}");
        assert!(store.database_info().unwrap().restore_pending.is_none(), "{what}: the mark is gone");
        assert_tidy(&cfg);
    }
    assert!(store.check_integrity().unwrap().is_empty());
}

/// Copies the files of a running database: what a power cut leaves behind.
fn crash_copy(from: &StoreConfig, to: &StoreConfig) {
    let folder = to.db_path.parent().unwrap();
    fs::create_dir_all(folder.join("backups")).unwrap();
    fs::copy(&from.db_path, &to.db_path).unwrap();
    fs::copy(beside(from, "-wal"), beside(to, "-wal")).unwrap();
    for entry in fs::read_dir(from.db_path.parent().unwrap().join("backups")).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), folder.join("backups").join(entry.file_name())).unwrap();
    }
}

#[test]
fn a_restore_interrupted_at_any_point_leaves_a_whole_database() {
    let dir = TempDir::new("interrupted");
    let source = config(&dir, 30, 0.0);
    let store = Store::open(source.clone()).unwrap();
    insert(&store, &["e1"]);
    let backup = store.backup_create(false).unwrap().name;
    insert(&store, &["e2", "e3"]); // only in the write-ahead log
    assert!(fs::metadata(beside(&source, "-wal")).unwrap().len() > 0);

    let at = |name: &str| {
        let cfg = StoreConfig { db_path: dir.path().join(name).join("anpr.db"), ..source.clone() };
        crash_copy(&source, &cfg);
        cfg
    };
    let old = ["e1", "e2", "e3"];

    // Marked, then the power failed: the log of the old database is saved with it.
    let cfg = at("marked");
    fs::write(beside(&cfg, ".restore"), &backup).unwrap();
    let restored = Store::open(cfg.clone()).unwrap();
    assert_eq!(last_restore(&restored)["ok"], true);
    assert_eq!(events(&restored), ["e1"]);
    let saved = restored.backup_list().unwrap().into_iter().find(|b| b.name.contains("before")).unwrap().name;
    restored.restore_schedule(&saved).unwrap();
    drop(restored);
    assert_eq!(events(&Store::open(cfg.clone()).unwrap()), old);
    assert_tidy(&cfg);

    // Stopped while copying: the mark is still there, half a copy lies around.
    let cfg = at("copying");
    fs::write(beside(&cfg, ".restore"), &backup).unwrap();
    fs::write(beside(&cfg, ".restoring"), b"half a file").unwrap();
    fs::write(beside(&cfg, ".restoring-wal"), b"and a log").unwrap();
    let restored = Store::open(cfg.clone()).unwrap();
    assert_eq!(last_restore(&restored)["ok"], true);
    assert_eq!(events(&restored), ["e1"]);
    drop(restored);
    assert_tidy(&cfg);

    // Stopped between clearing the mark and the rename: the old one stays and it is said.
    let cfg = at("before-rename");
    fs::copy(cfg.db_path.parent().unwrap().join("backups").join(&backup), beside(&cfg, ".restoring")).unwrap();
    let kept = Store::open(cfg.clone()).unwrap();
    assert_eq!(last_restore(&kept)["ok"], false);
    assert_eq!(events(&kept), old);
    drop(kept);
    assert_tidy(&cfg);
    assert!(Store::open(cfg).unwrap().database_info().unwrap().last_restore.is_none(), "said once");
}

#[test]
fn a_restore_waits_for_no_other_process_and_replaces_a_damaged_database() {
    let dir = TempDir::new("damaged-current");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    insert(&store, &["e1"]);
    let backup = store.backup_create(false).unwrap().name;
    insert(&store, &["e2"]);
    store.restore_schedule(&backup).unwrap();
    drop(store);

    // Another program has the database open (and read a row): the current one stays.
    let other = rusqlite::Connection::open(&cfg.db_path).unwrap();
    let mut st = other.prepare("SELECT id FROM events").unwrap();
    let mut rows = st.query([]).unwrap();
    assert!(rows.next().unwrap().is_some());
    let store = Store::open(cfg.clone()).unwrap();
    assert_eq!(last_restore(&store)["ok"], false);
    assert_eq!(events(&store), ["e1", "e2"]);
    drop(rows);
    drop(st);
    drop(other);

    // The current database is damaged, which is what restores are for.
    store.restore_schedule(&backup).unwrap();
    drop(store);
    overwrite_middle(&cfg.db_path);
    let store = Store::open(cfg.clone()).unwrap();
    let report = last_restore(&store);
    assert_eq!(report["ok"], true, "{report}");
    assert_eq!(events(&store), ["e1"]);
    let copy = store.backup_list().unwrap().into_iter().find(|b| b.name.ends_with("-damaged.db")).expect("kept as it was");
    assert!(is_invalid_input(&store.restore_schedule(&copy.name).unwrap_err()));

    // No database at all.
    store.restore_schedule(&backup).unwrap();
    drop(store);
    fs::remove_file(&cfg.db_path).unwrap();
    let store = Store::open(cfg.clone()).unwrap();
    assert_eq!(last_restore(&store)["ok"], true);
    assert_eq!(events(&store), ["e1"]);
    assert_tidy(&cfg);
}

#[test]
fn a_database_with_damaged_counters_opens_and_is_replaced() {
    let dir = TempDir::new("damaged-counters");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    insert(&store, &["e1"]);
    let backup = store.backup_create(false).unwrap().name;
    insert(&store, &["e2", "e3"]);
    let seen = store.newest_number().unwrap();
    store.note_numbers().unwrap();
    drop(store);
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    let page: i64 = conn.query_row("SELECT rootpage FROM sqlite_schema WHERE name = 'sqlite_sequence'", [], |r| r.get(0)).unwrap();
    let size: i64 = conn.query_row("PRAGMA page_size", [], |r| r.get(0)).unwrap();
    drop(conn);
    let mut bytes = fs::read(&cfg.db_path).unwrap();
    bytes[((page - 1) * size) as usize..(page * size) as usize].fill(0x55);
    fs::write(&cfg.db_path, bytes).unwrap();

    // It can be read, says what is wrong, and a backup can take its place.
    let store = Store::open(cfg.clone()).unwrap();
    assert_eq!(events(&store), ["e1", "e2", "e3"]);
    assert!(store.newest_number().is_err() && !store.check_integrity().unwrap().is_empty());
    store.restore_schedule(&backup).unwrap();
    drop(store);
    let store = Store::open(cfg).unwrap();
    assert_eq!(last_restore(&store)["ok"], true);
    assert_eq!(events(&store), ["e1"]);
    assert!(store.newest_number().unwrap() > seen, "numbers that were given out do not come again");
}

#[test]
fn an_older_backup_is_upgraded() {
    let dir = TempDir::new("old-backup");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    insert(&store, &["now"]);
    let name = store.backup_create(false).unwrap().name;
    // Turned into what version 2 looked like.
    let conn = rusqlite::Connection::open(store.backup_path(&name).unwrap()).unwrap();
    conn.execute_batch(
        "DROP TABLE api_keys; DROP TABLE companies; DROP TABLE company_usage; DROP TABLE webhooks; DROP TABLE settings;
         DROP TABLE watchlist;
         CREATE TABLE watchlist (id INTEGER PRIMARY KEY AUTOINCREMENT, plate TEXT NOT NULL, list TEXT NOT NULL,
             label TEXT, notes TEXT, fuzzy INTEGER NOT NULL DEFAULT 1, created_ms INTEGER NOT NULL,
             expires_ms INTEGER, UNIQUE (plate, list));
         INSERT INTO watchlist (id, plate, list, created_ms) VALUES (7, 'KA05MN1234', 'blacklist', 1);
         PRAGMA user_version = 2;",
    )
    .unwrap();
    drop(conn);
    store.restore_schedule(&name).unwrap();
    drop(store);
    let store = Store::open(cfg).unwrap();
    assert_eq!(last_restore(&store)["ok"], true);
    assert_eq!(store.schema_version().unwrap(), SCHEMA_VERSION);
    assert_eq!(store.watch_check("KA05MN1234").unwrap()[0].entry_id, 7);
    assert_eq!(events(&store), ["now"]);
}

#[test]
fn settings_are_kept_and_removed() {
    let dir = TempDir::new("settings");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    assert!(store.settings().unwrap().is_empty());
    store.setting_set("retention_days", &json!(14)).unwrap();
    store.setting_set("backup_keep", &json!(7)).unwrap();
    store.setting_set("retention_days", &json!({"a": [1, null]})).unwrap();
    assert!(is_invalid_input(&store.setting_set(" ", &json!(1)).unwrap_err()));
    drop(store);
    let store = Store::open(cfg).unwrap();
    assert_eq!(Value::Object(store.settings().unwrap()), json!({"backup_keep": 7, "retention_days": {"a": [1, null]}}));
    store.setting_set("backup_keep", &Value::Null).unwrap();
    store.setting_set("never_set", &Value::Null).unwrap();
    assert_eq!(store.settings().unwrap().len(), 1);
}

#[test]
fn retention_can_be_changed_while_running() {
    let dir = TempDir::new("retention-change");
    let store = open(&dir, 0, 0.0);
    let now = now_ms();
    for days in [1, 5, 20, 40] {
        let id = format!("d{days}");
        let ts = now - days * DAY;
        let mut ev = event(&id, ts);
        ev.full_image = Some(store.save_evidence("gate", ts, &id, "full", &[7; 1_000]).unwrap());
        store.insert_event(&mut ev).unwrap();
        set_stored(&dir, &id, ts);
    }
    assert_eq!(store.run_retention().unwrap()["events_deleted"], 0, "0 = keep forever");

    let report = store.run_retention_older_than(30).unwrap();
    assert_eq!((&report["events_deleted"], &report["retention_days"]), (&json!(1), &json!(30)));
    assert_eq!(store.database_info().unwrap().last_cleanup.unwrap(), report);
    assert_eq!(store.database_info().unwrap().retention_days, 0, "only for that run");
    assert_eq!(store.run_retention().unwrap()["events_deleted"], 0);
    assert!(is_invalid_input(&store.run_retention_older_than(0).unwrap_err()));

    store.set_retention(10, 0.0).unwrap();
    let info = store.database_info().unwrap();
    assert_eq!((info.retention_days, info.max_evidence_gb), (10, 0.0));
    assert_eq!(store.config().retention_days, 0, "what was given at the start");
    let report = store.run_retention().unwrap();
    assert_eq!((&report["events_deleted"], &report["evidence_bytes"]), (&json!(1), &json!(2_000)));

    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(is_invalid_input(&store.set_retention(1, bad).unwrap_err()));
    }
    assert_eq!(store.database_info().unwrap().retention_days, 10);
    store.set_retention(0, 0.000_001).unwrap();
    let report = store.run_retention().unwrap();
    assert_eq!((&report["events_deleted"], &report["size_cap"]["files_deleted"]), (&json!(0), &json!(1)));
    assert_eq!(events(&store), ["d1", "d5"]);
}

/// Vehicle numbers go on after a restart, after clean-up and after an older backup is restored.
#[test]
fn vehicle_numbers_never_start_again() {
    let dir = TempDir::new("vehicle-numbers");
    let cfg = config(&dir, 30, 0.0);
    let numbered = |store: &Store, id: &str, n: u64| {
        store.insert_event(&mut EventRecord { extra: json!({"track_id": n}), ..event(id, now_ms()) }).unwrap();
    };
    let store = Store::open(cfg.clone()).unwrap();
    assert_eq!(store.next_vehicle_number("gate").unwrap(), 1);
    numbered(&store, "a", 5);
    let backup = store.backup_create(false).unwrap();
    numbered(&store, "b", 9);
    numbered(&store, "c", 8);
    assert_eq!(store.next_vehicle_number("gate").unwrap(), 10);
    assert_eq!(store.next_vehicle_number("other").unwrap(), 1);
    store.restore_schedule(&backup.name).unwrap();
    drop(store);
    let store = Store::open(cfg).unwrap();
    assert_eq!(events(&store), ["a"]);
    assert_eq!(store.next_vehicle_number("gate").unwrap(), 10);
}

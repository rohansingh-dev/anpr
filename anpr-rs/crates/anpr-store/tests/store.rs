//! Integration tests of the SQLite store: schema, events and queries, watch list, cameras,
//! evidence files and retention.

mod common;

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use anpr_store::{
    EventQuery, EventRecord, SCHEMA_VERSION, Store, StoreError, StoredCamera, WatchEntry, WatchHit,
};
use common::{TempDir, config, ms, now_ms, open, set_stored, two_hours_old};
use serde_json::json;

const HOUR: i64 = 3_600_000;
const DAY: i64 = 24 * HOUR;

fn event(id: &str, camera: &str, ts_ms: i64, plate: Option<&str>) -> EventRecord {
    EventRecord {
        id: id.to_owned(),
        camera_id: camera.to_owned(),
        source: "rtsp".to_owned(),
        ts_ms,
        plate_text: plate.map(str::to_owned),
        plate_raw: plate.map(str::to_owned),
        plate_conf: plate.map(|_| 0.93),
        plate_valid: plate.is_some(),
        vehicle_type: "car".to_owned(),
        votes: 3,
        reads: 5,
        image_w: 1920,
        image_h: 1080,
        ..Default::default()
    }
}

fn watch(plate: &str, list: &str, fuzzy: bool, expires_ms: Option<i64>) -> WatchEntry {
    WatchEntry {
        id: 0,
        owner: String::new(),
        plate: plate.to_owned(),
        list: list.to_owned(),
        label: None,
        notes: None,
        fuzzy,
        created_ms: 0,
        expires_ms,
    }
}

fn ids(events: &[EventRecord]) -> Vec<&str> {
    events.iter().map(|e| e.id.as_str()).collect()
}

fn store_error(e: &anyhow::Error) -> Option<&StoreError> {
    e.downcast_ref::<StoreError>()
}

fn is_invalid_input(e: &anyhow::Error) -> bool {
    matches!(store_error(e), Some(StoreError::InvalidInput(_)))
}

#[test]
fn schema_is_created_with_wal_indexes_and_version() {
    let dir = TempDir::new("schema");
    let cfg = config(&dir, 30, 50.0);
    let store = Store::open(cfg.clone()).expect("open");
    assert_eq!(store.schema_version().unwrap(), SCHEMA_VERSION);
    assert!(SCHEMA_VERSION >= 1);
    assert!(cfg.db_path.is_file(), "database file (and its missing parent folder) created");
    assert!(cfg.evidence_dir.is_dir(), "evidence folder created");
    assert!(store.evidence_root().is_absolute());

    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    let mode: String = conn.query_row("PRAGMA journal_mode", [], |r| r.get(0)).unwrap();
    assert_eq!(mode.to_ascii_lowercase(), "wal");
    let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
    assert_eq!(version, SCHEMA_VERSION);
    let names: HashSet<String> = conn
        .prepare("SELECT name FROM sqlite_master WHERE type IN ('table', 'index')")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    for name in [
        "events",
        "watchlist",
        "cameras",
        "webhook_outbox",
        "idx_events_ts",
        "idx_events_camera_ts",
        "idx_events_plate",
        "idx_events_camera_seq",
        "idx_events_stats",
    ] {
        assert!(names.contains(name), "missing {name}; have {names:?}");
    }
    let plan: Vec<String> = conn
        .prepare("EXPLAIN QUERY PLAN SELECT seq FROM events WHERE camera_id = 'gate1' AND ts_ms >= 5")
        .unwrap()
        .query_map([], |r| r.get(3))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(plan.iter().any(|p| p.contains("idx_events_camera_ts")), "{plan:?}");
    drop(conn);

    // Reopening keeps the data and does not migrate again.
    let mut ev = event("evt_keep", "gate1", now_ms(), Some("KA05MN1234"));
    store.insert_event(&mut ev).unwrap();
    drop(store);
    let store = Store::open(cfg).expect("reopen");
    assert_eq!(store.schema_version().unwrap(), SCHEMA_VERSION);
    assert_eq!(store.get_event("evt_keep").unwrap().map(|e| e.seq), Some(ev.seq));
}

#[test]
fn a_database_from_a_newer_build_is_refused_untouched() {
    let dir = TempDir::new("schema-newer");
    let cfg = config(&dir, 30, 50.0);
    drop(Store::open(cfg.clone()).unwrap());
    let future = SCHEMA_VERSION + 5;
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    conn.pragma_update(None, "user_version", future).unwrap();
    drop(conn);

    let err = Store::open(cfg.clone()).expect_err("a newer schema must be refused");
    match store_error(&err) {
        Some(StoreError::SchemaTooNew { found, supported }) => {
            assert_eq!((*found, *supported), (future, SCHEMA_VERSION));
        }
        other => panic!("unexpected error {err:#} ({other:?})"),
    }
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
    assert_eq!(version, future, "the newer database is left as it was");
}

#[test]
fn invalid_configuration_is_rejected() {
    let dir = TempDir::new("bad-config");
    let mut cfg = config(&dir, 30, 50.0);
    cfg.max_evidence_gb = f64::NAN;
    assert!(Store::open(cfg.clone()).is_err());
    cfg.max_evidence_gb = -1.0;
    assert!(Store::open(cfg.clone()).is_err());
    cfg.max_evidence_gb = 1.0;
    cfg.db_path = PathBuf::new();
    assert!(Store::open(cfg).is_err());
}

#[test]
fn events_round_trip_with_every_field() {
    let dir = TempDir::new("roundtrip");
    let store = open(&dir, 30, 50.0);
    let ts = ms("2026-12-12T01:23:20.123Z");
    let full = store.save_evidence("gate1", ts, "evt_a", "full", b"\xFF\xD8full\xFF\xD9").unwrap();
    let crop = store.save_evidence("gate1", ts, "evt_a", "plate", b"\xFF\xD8plate\xFF\xD9").unwrap();
    let mut ev = EventRecord {
        id: "evt_a".into(),
        camera_id: "gate1".into(),
        source: "rtsp".into(),
        ts_ms: ts,
        ts: "overwritten from ts_ms".into(),
        plate_text: Some("ka-05 mn 1234".into()),
        plate_raw: Some("KA05MN1234".into()),
        plate_conf: Some(0.91),
        plate_valid: true,
        plate_format: Some("standard".into()),
        state_code: Some("KA".into()),
        vehicle_type: "car".into(),
        vehicle_type_conf: Some(0.88),
        vehicle_color: Some("white".into()),
        vehicle_color_conf: Some(0.7),
        direction: Some("in".into()),
        votes: 4,
        reads: 6,
        vehicle_bbox: Some([10.0, 20.0, 300.5, 400.25]),
        plate_bbox: Some([50.1, 60.2, 120.3, 90.4]),
        image_w: 1920,
        image_h: 1080,
        full_image: Some(full),
        plate_image: Some(crop),
        watchlist_hits: vec![WatchHit::default()],
        extra: json!({"plate_status": "confirmed", "track_id": 7, "nested": {"a": [1, 2]}}),
        ..Default::default()
    };
    store.insert_event(&mut ev).unwrap();
    assert!(ev.seq > 0);
    assert_eq!(ev.ts, "2026-12-12T01:23:20.123Z");
    assert_eq!(ev.plate_text.as_deref(), Some("KA05MN1234"));
    assert!(ev.watchlist_hits.is_empty(), "hits are recomputed from the watch list");

    let got = store.get_event("evt_a").unwrap().expect("stored");
    assert_eq!(serde_json::to_value(&got).unwrap(), serde_json::to_value(&ev).unwrap());
    assert_eq!(got.plate_bbox, Some([50.1, 60.2, 120.3, 90.4]));
    assert!(store.get_event("missing").unwrap().is_none());

    // Duplicate ids are reported as such.
    let mut dup = event("evt_a", "gate2", ts + 5, None);
    let err = store.insert_event(&mut dup).expect_err("duplicate id");
    assert!(matches!(store_error(&err), Some(StoreError::DuplicateEvent(id)) if id == "evt_a"), "{err:#}");

    // Missing id, time and vehicle type are filled in; seq keeps increasing.
    let mut auto = EventRecord { camera_id: "gate1".into(), ..Default::default() };
    store.insert_event(&mut auto).unwrap();
    assert!(auto.id.starts_with("evt_") && auto.id.len() > 20, "{}", auto.id);
    assert!(auto.seq > ev.seq);
    assert!((now_ms() - auto.ts_ms).abs() < 60_000);
    assert_eq!(auto.vehicle_type, "unknown");
    assert_eq!(auto.plate_text, None);

    // Image paths must be safe relative evidence paths.
    for bad in ["../secret.jpg", "/etc/passwd", "C:\\x.jpg", "gate1/../../x.jpg", "\\\\srv\\share\\x.jpg"] {
        let mut e = event("", "gate1", ts, None);
        e.full_image = Some(bad.into());
        let err = store.insert_event(&mut e).expect_err(bad);
        assert!(is_invalid_input(&err), "{bad}: {err:#}");
    }
    let mut e = event("bad\nid", "gate1", ts, None);
    assert!(is_invalid_input(&store.insert_event(&mut e).unwrap_err()));
}

/// Five events: three cameras' worth of plates, one without a plate.
fn seed_query_events(store: &Store, base: i64) {
    let rows = [
        ("e1", "gate1", 0, Some("KA05MN1234"), "car", Some("white"), true),
        ("e2", "gate1", 1_000, Some("KA05MN1235"), "truck", Some("red"), true),
        ("e3", "gate2", 2_000, Some("MH12AB0001"), "car", Some("black"), false),
        ("e4", "gate2", 3_000, None, "motorcycle", None, false),
        ("e5", "gate1", 4_000, Some("KA05MN1234"), "Car", Some("WHITE"), true),
    ];
    for (id, camera, offset, plate, vtype, color, valid) in rows {
        let mut ev = event(id, camera, base + offset, plate);
        ev.vehicle_type = vtype.into();
        ev.vehicle_color = color.map(str::to_owned);
        ev.plate_valid = valid;
        store.insert_event(&mut ev).unwrap();
    }
}

#[test]
fn queries_filter_by_plate_camera_time_type_colour_and_validity() {
    let dir = TempDir::new("query");
    let store = open(&dir, 30, 50.0);
    let base = ms("2026-11-30T08:00:00Z");
    seed_query_events(&store, base);
    let q = |f: &dyn Fn(&mut EventQuery)| {
        let mut query = EventQuery::default();
        f(&mut query);
        ids(&store.query_events(&query).unwrap()).into_iter().map(str::to_owned).collect::<Vec<_>>()
    };
    let plate = |p: &str, fuzzy: bool| {
        let p = p.to_owned();
        move |x: &mut EventQuery| {
            x.plate = Some(p.clone());
            x.fuzzy = fuzzy;
        }
    };

    assert_eq!(q(&|_| {}), ["e5", "e4", "e3", "e2", "e1"], "newest first");
    // Exact (after normalisation).
    assert_eq!(q(&plate("KA05MN1234", false)), ["e5", "e1"]);
    assert_eq!(q(&plate("ka-05 mn 1234", false)), ["e5", "e1"]);
    assert!(q(&plate("KAO5MN1234", false)).is_empty(), "exact search does not forgive OCR errors");
    assert!(q(&plate("---", false)).is_empty(), "a plate of punctuation matches nothing");
    // Fuzzy: O/0 is a cheap confusion; one full edit is still within 1.0; two are not.
    assert_eq!(q(&plate("KAO5MN1234", true)), ["e5", "e1"]);
    assert_eq!(q(&plate("KA05MN1294", true)), ["e5", "e1"]);
    assert_eq!(q(&plate("KA05MN123", true)), ["e5", "e2", "e1"], "one insertion");
    assert!(q(&plate("KA05NN1294", true)).is_empty());
    // Prefix.
    assert_eq!(q(&plate("KA05*", false)), ["e5", "e2", "e1"]);
    assert_eq!(q(&plate("ka 05*", false)), ["e5", "e2", "e1"]);
    assert_eq!(q(&plate("KA05MN1235*", false)), ["e2"]);
    assert_eq!(q(&plate("MH*", true)), ["e3"], "a prefix search ignores fuzzy");
    // LIKE wildcards in the input are not wildcards.
    assert!(q(&plate("_A05*", false)).is_empty());
    assert!(q(&plate("K%5*", false)).is_empty());
    assert_eq!(q(&plate("%*", false)), ["e5", "e3", "e2", "e1"], "empty prefix: any plate");
    assert_eq!(q(&plate("*", false)), ["e5", "e3", "e2", "e1"]);
    // Other filters.
    assert_eq!(q(&|x| x.camera_id = Some("gate2".into())), ["e4", "e3"]);
    assert!(q(&|x| x.camera_id = Some("GATE2".into())).is_empty(), "camera ids are exact");
    assert_eq!(
        q(&|x| {
            x.from_ms = Some(base + 1_000);
            x.to_ms = Some(base + 3_000);
        }),
        ["e4", "e3", "e2"]
    );
    assert_eq!(q(&|x| x.from_ms = Some(base + 3_000)), ["e5", "e4"]);
    assert_eq!(q(&|x| x.to_ms = Some(base + 1_000)), ["e2", "e1"]);
    assert_eq!(q(&|x| x.vehicle_type = Some("CAR".into())), ["e5", "e3", "e1"]);
    assert_eq!(q(&|x| x.color = Some("white".into())), ["e5", "e1"]);
    assert_eq!(q(&|x| x.valid_only = true), ["e5", "e2", "e1"]);
    assert_eq!(
        q(&|x| {
            x.camera_id = Some("gate1".into());
            x.plate = Some("KA05*".into());
            x.vehicle_type = Some("car".into());
            x.color = Some("White".into());
            x.valid_only = true;
            x.from_ms = Some(base);
        }),
        ["e5", "e1"]
    );
    // Hostile input is just data.
    assert!(q(&|x| x.camera_id = Some("gate1' OR '1'='1".into())).is_empty());
    assert!(q(&|x| x.vehicle_type = Some("car; DROP TABLE events; --".into())).is_empty());
    assert_eq!(q(&|_| {}).len(), 5);
}

#[test]
fn pages_and_limits() {
    let dir = TempDir::new("paging");
    let store = open(&dir, 0, 0.0);
    let base = now_ms() - DAY;
    for i in 0..520_i64 {
        let camera = if i % 2 == 0 { "gate1" } else { "gate2" };
        let mut ev = event(&format!("p{i:03}"), camera, base + i, Some(&format!("KA01AB{i:04}")));
        store.insert_event(&mut ev).unwrap();
    }
    let count = |limit: u32| store.query_events(&EventQuery { limit, ..Default::default() }).unwrap().len();
    assert_eq!(count(0), 50, "default limit");
    assert_eq!(count(7), 7);
    assert_eq!(count(100_000), 500, "maximum limit");

    // Walk one camera's events with before_seq: every event exactly once, newest first.
    let mut seen = Vec::new();
    let mut before = None;
    loop {
        let page = store
            .query_events(&EventQuery {
                camera_id: Some("gate1".into()),
                before_seq: before,
                limit: 64,
                ..Default::default()
            })
            .unwrap();
        let Some(last) = page.last() else { break };
        assert!(page.windows(2).all(|w| w[0].seq > w[1].seq));
        assert!(before.is_none_or(|b| page[0].seq < b));
        before = Some(last.seq);
        seen.extend(page.into_iter().map(|e| e.id));
    }
    assert_eq!(seen.len(), 260);
    assert_eq!(seen.iter().collect::<HashSet<_>>().len(), 260);
    assert_eq!(seen.first().map(String::as_str), Some("p518"));
    assert_eq!(seen.last().map(String::as_str), Some("p000"));

    // Fuzzy searches stop at the limit and keep the newest-first order: the plates one
    // digit away from KA01AB0001 are 0000-0009, 0011-0091 and 0101-0501.
    let fuzzy = |before_seq: Option<i64>| {
        store
            .query_events(&EventQuery {
                plate: Some("KA01AB0001".into()),
                fuzzy: true,
                before_seq,
                limit: 3,
                ..Default::default()
            })
            .unwrap()
    };
    let first = fuzzy(None);
    assert_eq!(ids(&first), ["p501", "p401", "p301"]);
    let next = fuzzy(first.last().map(|e| e.seq));
    assert_eq!(ids(&next), ["p201", "p101", "p091"]);
    let all = store
        .query_events(&EventQuery { plate: Some("KA01AB0001".into()), fuzzy: true, limit: 500, ..Default::default() })
        .unwrap();
    assert_eq!(all.len(), 24);
}

#[test]
fn watchlist_matches_exactly_fuzzily_and_honours_expiry() {
    let dir = TempDir::new("watch");
    let store = open(&dir, 30, 50.0);
    let now = now_ms();
    let stolen = store
        .watch_add(WatchEntry { label: Some("stolen".into()), ..watch("ka-05 mn 1234", " Blacklist ", false, None) })
        .unwrap();
    assert!(stolen.id > 0);
    assert_eq!((stolen.plate.as_str(), stolen.list.as_str()), ("KA05MN1234", "blacklist"));
    assert!(stolen.created_ms > 0);
    let vip = store.watch_add(watch("MH12AB0001", "vip", true, Some(now + HOUR))).unwrap();
    store.watch_add(watch("DL01C0001", "blacklist", true, Some(now - 1_000))).unwrap();
    assert_eq!(store.watch_list().unwrap().len(), 3, "expired entries are still listed");

    let hits = store.watch_check("KA 05 MN 1234").unwrap();
    assert_eq!(hits.len(), 1);
    let hit = &hits[0];
    assert_eq!((hit.entry_id, hit.list.as_str(), hit.plate.as_str()), (stolen.id, "blacklist", "KA05MN1234"));
    assert_eq!(hit.label.as_deref(), Some("stolen"));
    assert_eq!(hit.distance, 0.0);
    assert!(store.watch_check("KA05MN1294").unwrap().is_empty(), "entry is not fuzzy");

    let hits = store.watch_check("MH12A80001").unwrap();
    assert_eq!(hits.len(), 1, "B/8 confusion matches the fuzzy entry");
    assert_eq!(hits[0].entry_id, vip.id);
    assert!(hits[0].distance > 0.0 && hits[0].distance < 1.0, "{}", hits[0].distance);
    let hits = store.watch_check("MH12AB0007").unwrap();
    assert_eq!(hits.len(), 1, "one full edit is within the fuzzy limit");
    assert_eq!(hits[0].distance, 1.0);
    assert!(store.watch_check("MH12AB0077").unwrap().is_empty(), "two edits are not");
    assert!(store.watch_check("DL01C0001").unwrap().is_empty(), "expired");
    assert!(store.watch_check("").unwrap().is_empty());
    assert!(store.watch_check("--").unwrap().is_empty());

    // Adding the same plate to the same list updates the entry.
    let updated = store
        .watch_add(WatchEntry { label: Some("recovered".into()), ..watch("KA05MN1234", "blacklist", true, None) })
        .unwrap();
    assert_eq!(updated.id, stolen.id);
    assert_eq!(updated.created_ms, stolen.created_ms);
    assert!(updated.fuzzy);
    assert_eq!(updated.label.as_deref(), Some("recovered"));
    assert_eq!(store.watch_list().unwrap().len(), 3);
    // The same plate on another list is a separate entry.
    let other = store.watch_add(watch("KA05MN1234", "vip", false, None)).unwrap();
    assert_ne!(other.id, stolen.id);
    let hits = store.watch_check("KA05MN1234").unwrap();
    assert_eq!(hits.iter().map(|h| h.entry_id).collect::<Vec<_>>(), [stolen.id, other.id]);

    // Events carry their hits.
    let mut ev = event("hit", "gate1", now, Some("KA05MN1234"));
    store.insert_event(&mut ev).unwrap();
    assert_eq!(ev.watchlist_hits.len(), 2);
    let stored = store.get_event("hit").unwrap().unwrap();
    assert_eq!(stored.watchlist_hits.len(), 2);
    assert_eq!(stored.watchlist_hits[0].label.as_deref(), Some("recovered"));
    let stats = store.stats(now - HOUR, now + HOUR).unwrap();
    assert_eq!(stats["totals"]["alerts"], 1);

    assert!(store.watch_remove(stolen.id).unwrap());
    assert!(!store.watch_remove(stolen.id).unwrap());
    assert_eq!(store.watch_check("KA05MN1234").unwrap().len(), 1);

    let err = store.watch_add(watch("--", "blacklist", false, None)).unwrap_err();
    assert!(is_invalid_input(&err), "{err:#}");
}

#[test]
fn cameras_are_upserted_listed_and_deleted() {
    let dir = TempDir::new("cameras");
    let store = open(&dir, 30, 50.0);
    let cam = |id: &str, name: &str, created: i64| StoredCamera {
        id: id.into(),
        name: name.into(),
        config: json!({"url": "rtsp://10.0.0.5/stream", "fps": 10}),
        enabled: true,
        created_ms: created,
        updated_ms: created,
    };
    store.camera_upsert(&cam("gate1", "Main gate", 1_000)).unwrap();
    store.camera_upsert(&cam("gate0", "", 2_000)).unwrap();
    let mut changed = cam("gate1", "Main gate (north)", 9_000);
    changed.enabled = false;
    changed.config = json!({"url": "rtsp://10.0.0.6/stream"});
    store.camera_upsert(&changed).unwrap();

    let list = store.camera_list().unwrap();
    assert_eq!(list.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["gate1", "gate0"]);
    let g1 = &list[0];
    assert_eq!(g1.name, "Main gate (north)");
    assert!(!g1.enabled);
    assert_eq!((g1.created_ms, g1.updated_ms), (1_000, 9_000), "creation time is kept");
    assert_eq!(g1.config, json!({"url": "rtsp://10.0.0.6/stream"}));
    assert_eq!(list[1].name, "gate0", "an empty name defaults to the id");

    assert!(store.camera_update(&cam("gate1", "Main gate", 10_000)).unwrap());
    let g1 = store.camera_list().unwrap().remove(0);
    assert_eq!((g1.name.as_str(), g1.enabled, g1.created_ms, g1.updated_ms), ("Main gate", true, 1_000, 10_000));

    assert!(store.camera_delete("gate1").unwrap());
    assert!(!store.camera_delete("gate1").unwrap());
    assert!(!store.camera_update(&cam("gate1", "Main gate", 11_000)).unwrap(), "a deleted camera does not come back");
    assert_eq!(store.camera_list().unwrap().len(), 1);
    assert!(is_invalid_input(&store.camera_upsert(&cam("  ", "x", 1)).unwrap_err()));
}

#[test]
fn evidence_is_written_atomically_in_the_documented_layout() {
    let dir = TempDir::new("evidence");
    let store = open(&dir, 30, 50.0);
    let ts = ms("2026-03-04T05:06:07.089Z");
    let rel = store.save_evidence("gate 1", ts, "evt_1", "full", b"first").unwrap();
    assert_eq!(rel, "gate_1/20260304/050607089_evt_1_full.jpg");
    let path = store.evidence_path(&rel).expect("resolves");
    assert!(path.starts_with(store.evidence_root()));
    assert_eq!(std::fs::read(&path).unwrap(), b"first");

    // Writing again replaces the file; no temporary files are left behind.
    assert_eq!(store.save_evidence("gate 1", ts, "evt_1", "full", b"second").unwrap(), rel);
    assert_eq!(std::fs::read(&path).unwrap(), b"second");
    let names: Vec<String> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["050607089_evt_1_full.jpg"]);
    // Windows separators name the same file.
    assert_eq!(store.evidence_path(&rel.replace('/', "\\")), Some(path.clone()));

    // Hostile names are sanitised into a single safe folder and file name.
    for (camera, id, kind) in [("../../etc", "../x", "full/../../y"), ("CON", "evt", "plate"), ("..", "", "")] {
        let rel = store.save_evidence(camera, ts, id, kind, b"z").unwrap();
        assert_eq!(rel.split('/').count(), 3, "{rel}");
        let resolved = store.evidence_path(&rel).unwrap_or_else(|| panic!("{rel} resolves"));
        assert!(resolved.starts_with(store.evidence_root()));
    }
    assert!(store.save_evidence("CON", ts, "evt", "plate", b"z").unwrap().starts_with("_CON/"));

    assert!(is_invalid_input(&store.save_evidence("gate1", ts, "evt_2", "full", b"").unwrap_err()));
    assert!(store.save_evidence("gate1", -1, "evt_2", "full", b"x").is_err());
    assert!(store.save_evidence("gate1", i64::MAX, "evt_2", "full", b"x").is_err());
}

#[test]
fn evidence_paths_cannot_escape_the_root() {
    let dir = TempDir::new("traversal");
    let store = open(&dir, 30, 50.0);
    let secret = dir.path().join("secret.jpg");
    std::fs::write(&secret, b"secret").unwrap();
    let rel = store.save_evidence("gate1", ms("2026-03-04T05:06:07.089Z"), "evt_1", "full", b"jpeg").unwrap();
    let inside = store.evidence_path(&rel).expect("valid path resolves");
    let tmp = inside.with_file_name(".050607089_evt_1_full.jpg.abc.tmp");
    std::fs::write(&tmp, b"partial").unwrap();

    let attacks = [
        "../secret.jpg".to_owned(),
        "..\\secret.jpg".into(),
        "gate1/../../secret.jpg".into(),
        "gate1/20260304/../../../secret.jpg".into(),
        "gate1\\..\\..\\secret.jpg".into(),
        "./gate1/20260304/050607089_evt_1_full.jpg".into(),
        "gate1/./20260304/050607089_evt_1_full.jpg".into(),
        "gate1//20260304/050607089_evt_1_full.jpg".into(),
        "/gate1/20260304/050607089_evt_1_full.jpg".into(),
        "\\gate1\\20260304\\050607089_evt_1_full.jpg".into(),
        secret.to_string_lossy().into_owned(),
        inside.to_string_lossy().into_owned(),
        "C:/Windows/win.ini".into(),
        "C:\\Windows\\win.ini".into(),
        "c:secret.jpg".into(),
        "\\\\?\\C:\\Windows\\win.ini".into(),
        "\\\\server\\share\\x.jpg".into(),
        "//server/share/x.jpg".into(),
        "%2e%2e/secret.jpg".into(),
        "gate1/20260304/050607089_evt_1_full.jpg\0".into(),
        "gate1/20260304/050607089_evt_1_full.jpg:stream".into(),
        "gate1/20260304/050607089_evt_1_full.jpg ".into(),
        "gate1/20260304/050607089_evt_1_full.jpg.".into(),
        "gate1/20260304/".into(),
        "gate1/20260304".into(),
        "gate1".into(),
        String::new(),
        ".".into(),
        "..".into(),
        "...".into(),
        "CON".into(),
        "gate1/NUL.jpg".into(),
        "gate1/20260304/.050607089_evt_1_full.jpg.abc.tmp".into(),
        "gate1/20260304/missing.jpg".into(),
        "a/".repeat(600),
    ];
    for attack in &attacks {
        assert_eq!(store.evidence_path(attack), None, "{attack:?} must be rejected");
    }
}

#[cfg(unix)]
#[test]
fn evidence_symlinks_are_not_followed() {
    let dir = TempDir::new("symlink");
    let store = open(&dir, 30, 50.0);
    let secret = dir.path().join("secret.jpg");
    std::fs::write(&secret, b"secret").unwrap();
    let day = store.evidence_root().join("gate1").join("20260304");
    std::fs::create_dir_all(&day).unwrap();
    std::os::unix::fs::symlink(&secret, day.join("link.jpg")).unwrap();
    std::os::unix::fs::symlink(dir.path(), store.evidence_root().join("escape")).unwrap();
    assert_eq!(store.evidence_path("gate1/20260304/link.jpg"), None);
    assert_eq!(store.evidence_path("escape/secret.jpg"), None);
}

#[test]
fn retention_deletes_expired_events_and_their_files() {
    let dir = TempDir::new("retention-age");
    let store = open(&dir, 7, 0.0);
    let now = now_ms();
    let (old_ts, recent_ts) = (now - 10 * DAY, now - DAY);
    let image = [0xAB_u8; 100];
    let save = |camera: &str, ts: i64, id: &str, kind: &str| store.save_evidence(camera, ts, id, kind, &image).unwrap();

    let mut old = event("old", "gate1", old_ts, Some("KA05MN1234"));
    old.full_image = Some(save("gate1", old_ts, "old", "full"));
    old.plate_image = Some(save("gate1", old_ts, "old", "plate"));
    store.insert_event(&mut old).unwrap();
    let mut recent = event("recent", "gate1", recent_ts, Some("KA05MN1235"));
    recent.full_image = Some(save("gate1", recent_ts, "recent", "full"));
    store.insert_event(&mut recent).unwrap();
    // A file without an event in an expired day folder (e.g. left behind by a crash).
    let orphan = save("gate2", now - 20 * DAY, "orphan", "full");

    let doomed: Vec<PathBuf> = [old.full_image.as_deref(), old.plate_image.as_deref(), Some(orphan.as_str())]
        .into_iter()
        .flatten()
        .map(|rel| store.evidence_path(rel).expect("exists before retention"))
        .collect();

    // Just stored: this may be a recording from ten days ago, which is kept like all others.
    let report = store.run_retention().unwrap();
    assert_eq!((&report["events_deleted"], &report["files_deleted"]), (&json!(0), &json!(0)), "{report}");
    doomed.iter().for_each(|path| two_hours_old(path));
    let report = store.run_retention().unwrap();
    assert_eq!((&report["events_deleted"], &report["files_deleted"]), (&json!(0), &json!(1)), "only the orphan: {report}");
    assert!(store.get_event("old").unwrap().is_some() && doomed[0].exists() && doomed[1].exists());
    let orphan = store.evidence_root().join(save("gate2", now - 20 * DAY, "orphan", "full"));
    two_hours_old(&orphan);

    set_stored(&dir, "old", old_ts);
    let report = store.run_retention().unwrap();
    assert_eq!(report["events_deleted"], 1, "{report}");
    assert_eq!(report["files_deleted"], 3, "{report}");
    assert_eq!(report["bytes_freed"], 300, "{report}");
    assert_eq!(report["errors"], 0, "{report}");
    assert_eq!(report["retention_days"], 7);
    assert_eq!(report["evidence_bytes"], 100);
    let cutoff = report["cutoff_ms"].as_i64().expect("cutoff");
    assert!((cutoff - (now - 7 * DAY)).abs() < 60_000);
    assert!(report["dirs_removed"].as_u64().unwrap() >= 2, "{report}");
    for path in &doomed {
        assert!(!path.exists(), "{} should be deleted", path.display());
        assert!(!path.parent().unwrap().exists(), "expired day folder {} remains", path.parent().unwrap().display());
    }
    assert!(store.get_event("old").unwrap().is_none());
    let kept = store.get_event("recent").unwrap().expect("recent event kept");
    assert!(store.evidence_path(kept.full_image.as_deref().unwrap()).is_some());

    let again = store.run_retention().unwrap();
    assert_eq!((again["events_deleted"].as_u64(), again["files_deleted"].as_u64()), (Some(0), Some(0)));
}

#[test]
fn retention_enforces_the_size_cap_oldest_first() {
    let dir = TempDir::new("retention-size");
    // Keep events forever; cap evidence at about 2500 bytes (decimal gigabytes).
    let store = open(&dir, 0, 2.5e-6);
    let now = now_ms();
    let image = vec![0xAB_u8; 1_000];
    let mut events = Vec::new();
    for (i, (age_days, kinds)) in [(3, &["full"][..]), (2, &["full"][..]), (1, &["full", "plate"][..])].into_iter().enumerate() {
        let ts = now - age_days * DAY;
        let id = format!("e{i}");
        let mut ev = event(&id, "gate1", ts, Some("KA05MN1234"));
        for kind in kinds {
            let rel = store.save_evidence("gate1", ts, &id, kind, &image).unwrap();
            if *kind == "full" {
                ev.full_image = Some(rel);
            } else {
                ev.plate_image = Some(rel);
            }
        }
        store.insert_event(&mut ev).unwrap();
        events.push(ev);
    }
    let path_of = |rel: &Option<String>| store.evidence_root().join(rel.as_deref().unwrap());
    let oldest_dirs: Vec<PathBuf> =
        events[..2].iter().map(|e| path_of(&e.full_image).parent().unwrap().to_path_buf()).collect();

    let report = store.run_retention().unwrap();
    assert_eq!(report["events_deleted"], 0, "{report}");
    assert!(report["cutoff_ms"].is_null());
    let cap = &report["size_cap"];
    assert!((2_499..=2_500).contains(&cap["max_bytes"].as_u64().unwrap()), "{report}");
    assert_eq!(cap["bytes_before"], 4_000, "{report}");
    assert_eq!(cap["files_deleted"], 2, "{report}");
    assert_eq!(cap["events_updated"], 2, "{report}");
    assert_eq!(cap["over_cap"], false, "{report}");
    assert_eq!(report["evidence_bytes"], 2_000, "{report}");

    for (i, ev) in events[..2].iter().enumerate() {
        assert!(!path_of(&ev.full_image).exists(), "oldest image {i} deleted");
        let stored = store.get_event(&ev.id).unwrap().expect("event kept");
        assert_eq!(stored.full_image, None, "event {i} no longer points at the deleted file");
        assert_eq!(stored.plate_text.as_deref(), Some("KA05MN1234"));
    }
    for d in &oldest_dirs {
        assert!(!d.exists(), "emptied day folder {} removed", d.display());
    }
    let newest = store.get_event("e2").unwrap().unwrap();
    assert_eq!((&newest.full_image, &newest.plate_image), (&events[2].full_image, &events[2].plate_image));
    assert!(path_of(&newest.full_image).exists() && path_of(&newest.plate_image).exists());

    let again = store.run_retention().unwrap();
    assert_eq!(again["size_cap"]["files_deleted"], 0, "{again}");
}

#[test]
fn stats_aggregate_the_requested_range() {
    let dir = TempDir::new("stats");
    let store = open(&dir, 30, 50.0);
    let base = ms("2026-12-01T10:00:00Z");
    store.watch_add(watch("MH12AB0001", "blacklist", false, None)).unwrap();
    let rows = [
        ("s1", "gate1", base + 5 * 60_000, Some("KA05MN1234"), "car", true),
        ("s2", "gate1", base + 15 * 60_000, Some("KA05MN1234"), "car", true),
        ("s3", "gate2", base + 70 * 60_000, Some("MH12AB0001"), "truck", false),
        ("s4", "gate2", base + 130 * 60_000, None, "motorcycle", false),
        ("x1", "gate3", base - HOUR, Some("KA01AA0001"), "car", true),
    ];
    for (id, camera, ts, plate, vtype, valid) in rows {
        let mut ev = event(id, camera, ts, plate);
        ev.vehicle_type = vtype.into();
        ev.plate_valid = valid;
        if valid {
            ev.extra = json!({"plate_status": "confirmed"});
        }
        store.insert_event(&mut ev).unwrap();
    }
    let s = store.stats(base, base + 3 * HOUR - 1).unwrap();
    assert_eq!(
        s["totals"],
        json!({"events": 4, "plates_read": 3, "valid_plates": 2, "no_plate": 1, "alerts": 1,
               "unique_plates": 2, "cameras": 2})
    );
    assert_eq!(s["by_type"], json!({"car": 2, "truck": 1, "motorcycle": 1}));
    assert_eq!(s["by_camera"], json!({"gate1": 2, "gate2": 2}));
    assert_eq!(s["by_status"], json!({"confirmed": 2, "unknown": 2}));
    assert_eq!(
        s["by_hour"],
        json!([
            {"ts_ms": base, "count": 2, "plates": 2},
            {"ts_ms": base + HOUR, "count": 1, "plates": 1},
            {"ts_ms": base + 2 * HOUR, "count": 1, "plates": 0},
        ])
    );
    assert_eq!(s["top_plates"][0], json!({"plate": "KA05MN1234", "count": 2}));
    assert_eq!(s["read_rate"], 0.75);

    let empty = store.stats(base + 10 * DAY, base + 11 * DAY).unwrap();
    assert_eq!(empty["totals"]["events"], 0);
    assert_eq!(empty["read_rate"], 0.0);
    assert_eq!(empty["by_hour"].as_array().unwrap().len(), 25);
    assert!(store.stats(base, base - 1).unwrap()["by_hour"].as_array().unwrap().is_empty());
    assert!(store.stats(i64::MIN, i64::MAX).is_ok(), "extreme bounds are clamped");
}

#[test]
fn the_store_can_be_shared_between_threads() {
    let dir = TempDir::new("threads");
    let store = Arc::new(open(&dir, 30, 50.0));
    let base = now_ms();
    let workers: Vec<_> = (0..4)
        .map(|t| {
            let store = Arc::clone(&store);
            std::thread::spawn(move || {
                for i in 0..50 {
                    let mut ev = event(&format!("t{t}-{i}"), &format!("cam{t}"), base + i, Some("KA05MN1234"));
                    store.insert_event(&mut ev).unwrap();
                    if i % 10 == 0 {
                        let q = EventQuery { camera_id: Some(format!("cam{t}")), ..Default::default() };
                        assert!(!store.query_events(&q).unwrap().is_empty());
                        store.watch_check("KA05MN1234").unwrap();
                    }
                }
            })
        })
        .collect();
    for w in workers {
        w.join().expect("worker thread");
    }
    let all = store.query_events(&EventQuery { limit: 500, ..Default::default() }).unwrap();
    assert_eq!(all.len(), 200);
    assert_eq!(all.iter().map(|e| e.seq).collect::<HashSet<_>>().len(), 200);
}

#[test]
fn retention_removes_stale_temporary_files_only() {
    let dir = TempDir::new("retention-temp");
    let store = open(&dir, 0, 0.0);
    let ts = now_ms();
    let rel = store.save_evidence("gate1", ts, "evt_tmp", "full", b"kept").unwrap();
    let path = store.evidence_path(&rel).expect("evidence file");
    let folder = path.parent().unwrap().to_path_buf();
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    // Leftovers of interrupted writes, named like the real ones: one stale, one in progress.
    let stale = folder.join(format!(".{name}.0123456789abcdef0123456789abcdef.tmp"));
    let fresh = folder.join(format!(".{name}.fedcba9876543210fedcba9876543210.tmp"));
    std::fs::write(&stale, b"partial").unwrap();
    std::fs::write(&fresh, b"partial").unwrap();
    two_hours_old(&stale);

    let report = store.run_retention().unwrap();
    assert_eq!(report["temp_files_removed"], 1, "{report}");
    // Removed temporary files also count in the totals of deleted files and freed bytes.
    assert_eq!(
        (report["files_deleted"].as_u64(), report["bytes_freed"].as_u64(), report["errors"].as_u64()),
        (Some(1), Some(7), Some(0)),
        "{report}"
    );
    assert!(!stale.exists(), "a temporary file older than an hour is removed");
    assert!(fresh.exists(), "a write that may still be in progress is left alone");
    assert_eq!(std::fs::read(&path).unwrap(), b"kept");
}

/// Every page of `q` (walked with `before_seq`) must equal the matching events, newest
/// (highest `seq`) first, whichever index serves it.
fn assert_paged(store: &Store, all: &[EventRecord], q: &EventQuery) {
    let mut expected: Vec<(i64, &str)> = all
        .iter()
        .filter(|e| q.camera_id.as_deref().is_none_or(|c| c == e.camera_id))
        .filter(|e| q.from_ms.is_none_or(|from| e.ts_ms >= from) && q.to_ms.is_none_or(|to| e.ts_ms <= to))
        .filter(|e| q.plate.as_deref().is_none_or(|p| e.plate_text.as_deref() == Some(p)))
        .map(|e| (e.seq, e.id.as_str()))
        .collect();
    expected.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut got: Vec<(i64, String)> = Vec::new();
    let mut page = EventQuery { limit: 400, ..q.clone() };
    loop {
        let rows = store.query_events(&page).unwrap();
        assert!(rows.len() <= 400);
        let Some(last) = rows.last() else { break };
        page.before_seq = Some(last.seq);
        got.extend(rows.iter().map(|e| (e.seq, e.id.clone())));
    }
    let got: Vec<(i64, &str)> = got.iter().map(|(s, id)| (*s, id.as_str())).collect();
    assert_eq!(got.len(), expected.len(), "{q:?}");
    assert!(got == expected, "{q:?}: pages differ from the matching events");
}

#[test]
fn pages_are_complete_and_ordered_whichever_index_serves_them() {
    let dir = TempDir::new("paging-plans");
    let store = open(&dir, 0, 0.0);
    let base = ms("2026-01-01T00:00:00Z");
    // 3000 events with timestamps out of arrival order (cameras clocks differ, replays...):
    // ts order and seq order disagree, so time ranges must still page by seq.
    let mut all = Vec::with_capacity(3_000);
    for i in 0..3_000_i64 {
        let camera = if i % 10 == 0 { "rare" } else { ["gate1", "gate2"][usize::try_from(i % 2).unwrap()] };
        let ts = base + ((i * 7_919) % 3_000) * 60_000;
        let plate = format!("KA{:02}AB{:04}", i % 40, i % 700);
        let mut ev = event(&format!("evt_{i:05}"), camera, ts, Some(&plate));
        store.insert_event(&mut ev).unwrap();
        all.push(ev);
    }
    let minute = 60_000;
    for q in [
        EventQuery::default(),
        // Wide ranges (walked by seq) and narrow ones (served by the time indexes).
        EventQuery { from_ms: Some(base), to_ms: Some(base + 3_000 * minute), ..EventQuery::default() },
        EventQuery { from_ms: Some(base + 100 * minute), to_ms: Some(base + 2_900 * minute), ..EventQuery::default() },
        EventQuery { from_ms: Some(base + 500 * minute), to_ms: Some(base + 700 * minute), ..EventQuery::default() },
        EventQuery { from_ms: Some(base + 2_000 * minute), ..EventQuery::default() },
        EventQuery { to_ms: Some(base + 2_500 * minute), ..EventQuery::default() },
        EventQuery { camera_id: Some("gate1".into()), ..EventQuery::default() },
        EventQuery { camera_id: Some("rare".into()), from_ms: Some(base), to_ms: Some(base + 2_999 * minute), ..EventQuery::default() },
        EventQuery { camera_id: Some("gate2".into()), from_ms: Some(base + 10 * minute), to_ms: Some(base + 2_990 * minute), ..EventQuery::default() },
        EventQuery { camera_id: Some("gate2".into()), from_ms: Some(base + 600 * minute), to_ms: Some(base + 900 * minute), ..EventQuery::default() },
        EventQuery { plate: Some("KA07AB0047".into()), ..EventQuery::default() },
        EventQuery { plate: Some("KA07AB0047".into()), from_ms: Some(base), to_ms: Some(base + 1_500 * minute), ..EventQuery::default() },
        EventQuery { from_ms: Some(base + 4_000 * minute), to_ms: Some(base + 5_000 * minute), ..EventQuery::default() },
        EventQuery { camera_id: Some("nowhere".into()), from_ms: Some(base), to_ms: Some(base + 3_000 * minute), ..EventQuery::default() },
    ] {
        assert_paged(&store, &all, &q);
    }
}

/// A vehicle is saved at first sight and replaced when it is finished: pollers get it once,
/// finished, and nothing of the first version stays.
#[test]
fn an_event_in_view_is_replaced_and_polled_once() {
    let dir = TempDir::new("in-view");
    let store = Store::open(config(&dir, 30, 50.0)).expect("open");
    let mut first = event("evt_a", "gate", 1_700_000_000_000, None);
    first.extra = serde_json::json!({"track_id": 1, "in_view": true});
    store.replace_event_for("", &mut first).unwrap();
    let mut other = event("evt_b", "gate", 1_700_000_000_500, None);
    store.insert_event(&mut other).unwrap();
    let poll = |after| store.query_events(&EventQuery { after_seq: Some(after), ..Default::default() }).unwrap();
    assert_eq!(poll(0).iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["evt_b"]);
    assert_eq!(store.query_events(&EventQuery::default()).unwrap().len(), 2);

    let mut last = event("evt_a", "gate", 1_700_000_001_000, Some("DL1CAB1234"));
    last.extra = serde_json::json!({"track_id": 1});
    store.replace_event_for("", &mut last).unwrap();
    assert!(last.seq > other.seq);
    let new = poll(other.seq);
    assert_eq!((new.len(), new[0].plate_text.as_deref()), (1, Some("DL1CAB1234")));
    assert_eq!(store.query_events(&EventQuery::default()).unwrap().len(), 2);

    let mut left = event("evt_c", "gate", 1_700_000_002_000, None);
    left.extra = serde_json::json!({"track_id": 2, "in_view": true});
    store.replace_event_for("", &mut left).unwrap();
    assert!(poll(last.seq).is_empty());
    assert_eq!(store.finish_events_in_view().unwrap(), 1);
    assert_eq!(poll(last.seq)[0].id, "evt_c");
    assert_eq!(store.finish_events_in_view().unwrap(), 0);
    assert!(store.remove_event("evt_c").unwrap() && !store.remove_event("evt_c").unwrap());
}

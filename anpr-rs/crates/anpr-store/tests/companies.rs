//! Integration tests of companies: keys, usage, and that what belongs to one company never
//! shows up at another.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use anpr_store::{ApiKey, Company, EventQuery, EventRecord, Store, StoreError, StoredCamera, UsageDay, WatchEntry};
use common::{TempDir, config, now_ms, open};
use rusqlite::params;
use serde_json::json;

const PLATE: &str = "KA05MN1234";

fn company(id: &str, name: &str) -> Company {
    Company {
        id: id.to_owned(),
        name: name.to_owned(),
        contact: "ops@example.com".to_owned(),
        enabled: true,
        requests_per_minute: 60,
        images_per_day: 0,
        max_cameras: 4,
        allow_lan: false,
        expires_ms: None,
        created_ms: 1_000,
        updated_ms: 1_000,
    }
}

fn key(id: &str, company_id: &str, digit: char) -> ApiKey {
    ApiKey {
        id: id.to_owned(),
        company_id: company_id.to_owned(),
        name: "Main".to_owned(),
        key_hash: digit.to_string().repeat(64),
        hint: "anpr_3f9c...a71b".to_owned(),
        created_ms: 2_000,
        last_used_ms: None,
    }
}

fn event(id: &str, camera: &str, ts_ms: i64, plate: &str) -> EventRecord {
    EventRecord {
        id: id.to_owned(),
        camera_id: camera.to_owned(),
        ts_ms,
        plate_text: Some(plate.to_owned()),
        plate_valid: true,
        vehicle_type: "car".to_owned(),
        extra: json!({"plate_status": "confirmed"}),
        ..Default::default()
    }
}

fn watch(owner: &str, plate: &str) -> WatchEntry {
    WatchEntry {
        id: 0,
        owner: owner.to_owned(),
        plate: plate.to_owned(),
        list: "blacklist".to_owned(),
        label: None,
        notes: None,
        fuzzy: true,
        created_ms: 0,
        expires_ms: None,
    }
}

fn camera(id: &str) -> StoredCamera {
    StoredCamera { id: id.to_owned(), name: String::new(), config: json!({}), enabled: true, created_ms: 1, updated_ms: 1 }
}

fn prefix(p: &str) -> EventQuery {
    EventQuery { camera_prefix: Some(p.to_owned()), ..EventQuery::default() }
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

fn in_use(e: &anyhow::Error) -> bool {
    matches!(store_error(e), Some(StoreError::CompanyIdInUse(_)))
}

#[test]
fn companies_and_keys_are_stored_and_changed() {
    let dir = TempDir::new("companies");
    let store = open(&dir, 30, 0.0);
    let mut acme = company("acme", "  Acme VMS ");
    acme.expires_ms = Some(9_000);
    store.company_insert(&acme, &key("key_1", "acme", 'a')).unwrap();
    store.company_insert(&company("zeta", "alpha Security"), &key("key_2", "zeta", 'b')).unwrap();
    acme.name = "Acme VMS".into();
    assert_eq!(store.company_list().unwrap(), [acme.clone(), company("zeta", "alpha Security")]);

    // The same id, a bad first key: nothing is stored.
    assert!(in_use(&store.company_insert(&acme, &key("key_3", "acme", 'c')).unwrap_err()));
    assert!(is_invalid_input(&store.company_insert(&company("neu", "N"), &key("key_3", "acme", 'c')).unwrap_err()));
    assert!(store.company_insert(&company("neu", "N"), &key("key_3", "neu", 'a')).is_err(), "key hash exists");
    let mut plain = key("key_3", "neu", 'c');
    plain.key_hash = "anpr_plainkey".into();
    assert!(is_invalid_input(&store.company_insert(&company("neu", "N"), &plain).unwrap_err()));
    for id in ["admin", "api", "upload", "test", "Acme", "a.b", ""] {
        assert!(is_invalid_input(&store.company_insert(&company(id, "N"), &key("key_3", id, 'c')).unwrap_err()), "{id}");
    }
    assert!(is_invalid_input(&store.company_insert(&company("neu", " "), &key("key_3", "neu", 'c')).unwrap_err()));
    assert_eq!((store.company_list().unwrap().len(), store.api_key_list().unwrap().len()), (2, 2));

    let mut changed = Company { enabled: false, name: "Acme".into(), max_cameras: 0, created_ms: 5, updated_ms: 7, ..acme.clone() };
    changed.expires_ms = None;
    assert!(store.company_update(&changed).unwrap());
    changed.created_ms = acme.created_ms;
    assert_eq!(store.company_list().unwrap()[0], changed);
    assert!(!store.company_update(&company("nobody", "N")).unwrap());

    let second = ApiKey { created_ms: 3_000, name: "Site Pune".into(), ..key("key_4", "acme", 'd') };
    store.api_key_insert(&second).unwrap();
    assert!(is_invalid_input(&store.api_key_insert(&key("key_5", "nobody", 'e')).unwrap_err()));
    let keys: Vec<String> = store.api_key_list().unwrap().into_iter().map(|k| k.id).collect();
    assert_eq!(keys, ["key_1", "key_2", "key_4"]);
    assert!(!store.api_key_delete("zeta", "key_4").unwrap(), "a key of another company");
    assert!(store.api_key_delete("acme", "key_4").unwrap());
    assert!(!store.api_key_delete("acme", "key_4").unwrap());
}

#[test]
fn usage_adds_up_per_company_and_day() {
    let dir = TempDir::new("usage");
    let store = open(&dir, 30, 0.0);
    store.company_insert(&company("acme", "A"), &key("key_1", "acme", 'a')).unwrap();
    store.company_insert(&company("zeta", "Z"), &key("key_2", "zeta", 'b')).unwrap();
    let day = |id: &str, day: &str, n: u64| UsageDay {
        company_id: id.into(),
        day: day.into(),
        requests: n,
        images: 2 * n,
        plates: 3 * n,
        errors: 4 * n,
        busy_ms: 5 * n,
    };
    store.usage_add(&[day("acme", "2026-12-22", 1), day("acme", "2026-12-23", 10), day("nobody", "2026-12-23", 9)], &[]).unwrap();
    store.usage_add(&[day("acme", "2026-12-23", 5), day("zeta", "2026-12-23", 2)], &[("key_1".into(), 500)]).unwrap();
    store.usage_add(&[], &[("key_1".into(), 400), ("key_x".into(), 1)]).unwrap();
    assert_eq!(store.usage_list(None, "2026-12-23").unwrap(), [day("acme", "2026-12-23", 15), day("zeta", "2026-12-23", 2)]);
    assert_eq!(store.usage_list(Some("acme"), "2026-01-01").unwrap(), [day("acme", "2026-12-22", 1), day("acme", "2026-12-23", 15)]);
    assert!(store.usage_list(Some("nobody"), "2026-01-01").unwrap().is_empty());
    let used: Vec<Option<i64>> = store.api_key_list().unwrap().into_iter().map(|k| k.last_used_ms).collect();
    assert_eq!(used, [Some(500), None], "never moved backwards");
}

#[test]
fn an_id_with_old_cameras_or_events_cannot_be_taken() {
    let dir = TempDir::new("prefix-in-use");
    let store = open(&dir, 30, 0.0);
    store.insert_event(&mut event("e1", "ACME.gate", 5, PLATE)).unwrap();
    store.camera_upsert(&camera("Zeta.gate")).unwrap();
    store.insert_event(&mut event("e2", "newco", 5, PLATE)).unwrap();
    assert!(store.camera_prefix_in_use("acme.").unwrap());
    assert!(store.camera_prefix_in_use("zeta.").unwrap());
    assert!(!store.camera_prefix_in_use("newco.").unwrap());
    assert!(!store.camera_prefix_in_use("acm.").unwrap());
    assert!(in_use(&store.company_insert(&company("acme", "A"), &key("k", "acme", 'a')).unwrap_err()));
    assert!(in_use(&store.company_insert(&company("zeta", "A"), &key("k", "zeta", 'a')).unwrap_err()));
    store.company_insert(&company("newco", "A"), &key("k", "newco", 'a')).unwrap();
}

#[test]
fn two_companies_never_see_each_other() {
    let dir = TempDir::new("two-companies");
    let store = open(&dir, 30, 0.0);
    let now = now_ms();
    store.company_insert(&company("acme", "A"), &key("key_1", "acme", 'a')).unwrap();
    store.company_insert(&company("acmeb", "B"), &key("key_2", "acmeb", 'b')).unwrap();
    let mine = store.watch_add(watch("acme", PLATE)).unwrap();
    let theirs = store.watch_add(watch("acmeb", PLATE)).unwrap();
    let admins = store.watch_add(watch("", PLATE)).unwrap();
    assert_eq!((mine.owner.as_str(), theirs.owner.as_str(), admins.owner.as_str()), ("acme", "acmeb", ""));
    assert!(mine.id != theirs.id && theirs.id != admins.id, "one entry per owner");
    assert_eq!(store.watch_add(watch("acme", PLATE)).unwrap().id, mine.id, "the same owner updates its entry");

    // The same plate at the same time everywhere; look-alike camera names included.
    let cameras = [("acme", "acme.gate-1"), ("acme", "acme.gate_2"), ("acmeb", "acmeb.gate-1"), ("", "ACME.gate-1"), ("", "acme"), ("", "gate-1")];
    let mut files = Vec::new();
    for i in 0..30 {
        for (n, (owner, cam)) in cameras.into_iter().enumerate() {
            let id = format!("evt_{i}_{n}");
            let ts = now - 1_000 * i;
            let mut ev = event(&id, cam, ts, PLATE);
            if i == 0 {
                let rel = store.save_evidence(cam, ts, &id, "full", b"jpeg").unwrap();
                files.push((cam, rel.clone()));
                ev.full_image = Some(rel);
            }
            store.insert_event_for(owner, &mut ev).unwrap();
            let hits: Vec<i64> = ev.watchlist_hits.iter().map(|h| h.entry_id).collect();
            let expected = match owner {
                "acme" => mine.id,
                "acmeb" => theirs.id,
                _ => admins.id,
            };
            assert_eq!(hits, [expected], "{cam}");
        }
    }

    let filters = [
        EventQuery::default(),
        EventQuery { plate: Some(PLATE.into()), ..EventQuery::default() },
        EventQuery { plate: Some("KA05*".into()), ..EventQuery::default() },
        EventQuery { plate: Some("KAO5MN1234".into()), fuzzy: true, ..EventQuery::default() },
        EventQuery { from_ms: Some(0), confirmed_only: true, valid_only: true, vehicle_type: Some("CAR".into()), ..EventQuery::default() },
    ];
    for (company, own) in [("acme.", vec!["acme.gate-1", "acme.gate_2"]), ("acmeb.", vec!["acmeb.gate-1"])] {
        for filter in &filters {
            let q = EventQuery { camera_prefix: Some(company.into()), limit: 500, ..filter.clone() };
            let page = store.query_events(&q).unwrap();
            assert_eq!(page.len(), 30 * own.len(), "{q:?}");
            assert!(page.iter().all(|e| own.contains(&e.camera_id.as_str())), "{q:?}");
            assert!(page.windows(2).all(|w| w[0].seq > w[1].seq), "newest first");
            let poll = store.query_events(&EventQuery { after_seq: Some(0), ..q }).unwrap();
            assert!(poll.iter().rev().map(|e| e.seq).eq(page.iter().map(|e| e.seq)), "the same, oldest first");
        }
        let stats = store.stats_for(Some(company), 0, i64::MAX).unwrap();
        assert_eq!(stats["totals"]["events"], 30 * own.len());
        assert_eq!(stats["totals"]["cameras"], own.len());
        assert_eq!(stats["totals"]["alerts"], 30 * own.len());
        assert_eq!(stats["by_status"]["confirmed"], 30 * own.len());
    }
    // A camera of others, also with wildcards, answers like one that does not exist.
    for camera in ["acmeb.gate-1", "ACME.gate-1", "gate-1", "acme", "acme.nothing"] {
        let q = EventQuery { camera_id: Some(camera.into()), ..prefix("acme.") };
        assert!(store.query_events(&q).unwrap().is_empty(), "{camera}");
    }
    let own = EventQuery { camera_id: Some("acme.gate_2".into()), limit: 7, ..prefix("acme.") };
    assert_eq!(store.query_events(&own).unwrap().len(), 7);
    for odd in ["acme%", "%", "acme_", "acme.gate%", "Acme.", "nobody."] {
        assert!(store.query_events(&prefix(odd)).unwrap().is_empty(), "{odd}");
        assert_eq!(store.stats_for(Some(odd), 0, i64::MAX).unwrap()["totals"]["events"], 0, "{odd}");
    }
    assert_eq!(store.query_events(&prefix("acme.gate_")).unwrap().len(), 30);
    assert_eq!(store.stats_for(None, 0, i64::MAX).unwrap(), store.stats(0, i64::MAX).unwrap());
    assert_eq!(store.stats(0, i64::MAX).unwrap()["totals"]["events"], 180);

    // Watch lists.
    assert_eq!(store.watch_list().unwrap().len(), 3);
    assert_eq!(store.watch_list_for("acme").unwrap().iter().map(|e| e.id).collect::<Vec<_>>(), [mine.id]);
    assert!(!store.watch_remove_for("acme", theirs.id).unwrap() && !store.watch_remove_for("", mine.id).unwrap());
    assert_eq!(store.watch_check_for("acmeb", PLATE).unwrap()[0].entry_id, theirs.id);
    assert!(store.watch_remove_for("acmeb", theirs.id).unwrap());
    assert!(store.watch_check_for("acmeb", PLATE).unwrap().is_empty());
    assert_eq!(store.watch_check(PLATE).unwrap()[0].entry_id, admins.id);

    // Deleting the data of one leaves everything of the others, also a picture of another
    // camera that an event of this company names.
    let foreign = files.iter().find(|(cam, _)| *cam == "acmeb.gate-1").unwrap().1.clone();
    let mut thief = event("evt_thief", "acme.gate-1", now, PLATE);
    thief.full_image = Some(foreign);
    store.insert_event_for("acme", &mut thief).unwrap();
    // Pictures no event names: kept with `annotate`, or left behind by a crash.
    let mine = store.save_evidence("acme.upload", now, "evt_seen", "annotated", b"jpeg").unwrap();
    let theirs = store.save_evidence("acmeb.upload", now, "evt_seen", "annotated", b"jpeg").unwrap();
    assert!(is_invalid_input(&store.delete_events_of("").unwrap_err()));
    assert_eq!(store.delete_events_of("acme.").unwrap(), (61, 3, 0));
    assert!(store.evidence_path(&mine).is_none() && store.evidence_path(&theirs).is_some());
    assert_eq!(store.delete_events_of("acme.").unwrap(), (0, 0, 0));
    assert!(store.query_events(&prefix("acme.")).unwrap().is_empty());
    assert_eq!(store.stats(0, i64::MAX).unwrap()["totals"]["events"], 120);
    // On Windows the folder of ACME.gate-1 is the one of acme.gate-1; its file must stay.
    for (cam, rel) in &files {
        assert_eq!(store.evidence_path(rel).is_some(), !cam.starts_with("acme."), "{rel}");
    }
}

#[test]
fn cameras_are_read_and_counted_one_by_one() {
    let dir = TempDir::new("camera-get");
    let store = open(&dir, 30, 0.0);
    for id in ["acme.gate", "acme.yard", "acmeb.gate", "ACME.gate", "gate"] {
        store.camera_upsert(&camera(id)).unwrap();
    }
    assert_eq!(store.camera_get("acme.gate").unwrap().unwrap().id, "acme.gate");
    assert!(store.camera_get("acme").unwrap().is_none());
    assert_eq!(store.camera_ids("acme.").unwrap().len(), 2);
    assert!(store.camera_ids("acme.").unwrap().contains(&"acme.yard".to_string()));
    assert_eq!((store.camera_ids("").unwrap().len(), store.camera_ids("acme_").unwrap().len()), (5, 0));
}

#[test]
fn deleting_a_company_takes_everything_but_its_events() {
    let dir = TempDir::new("company-delete");
    let cfg = config(&dir, 30, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    for (id, digit) in [("acme", 'a'), ("acmeb", 'b')] {
        store.company_insert(&company(id, id), &key(&format!("key_{id}"), id, digit)).unwrap();
        store.watch_add(watch(id, PLATE)).unwrap();
        store.camera_upsert(&camera(&format!("{id}.gate"))).unwrap();
        store.insert_event_for(id, &mut event(&format!("evt_{id}"), &format!("{id}.gate"), 5, PLATE)).unwrap();
        store
            .usage_add(&[UsageDay { company_id: id.into(), day: "2026-12-23".into(), requests: 1, ..Default::default() }], &[])
            .unwrap();
    }
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    for (hook, owner) in [("wh_a", "acme"), ("wh_b", "acmeb"), ("wh_admin", "")] {
        conn.execute(
            "INSERT INTO webhooks (id, owner, url, config, created_ms, updated_ms) VALUES (?1, ?2, 'https://x', '{}', 1, 1)",
            [hook, owner],
        )
        .unwrap();
        for status in ["pending", "delivered", "dead"] {
            conn.execute(
                "INSERT INTO webhook_outbox (delivery_id, endpoint_url, event_kind, camera_id, body, status, \
                 next_attempt_ms, created_ms, updated_ms) VALUES (?1, ?2, 'plate', 'acme.gate', '{}', ?3, 1, 1, 1)",
                params![format!("{hook}-{status}"), hook, status],
            )
            .unwrap();
        }
    }
    assert!(!store.company_delete("nobody").unwrap());
    assert!(!store.company_delete("acme.").unwrap());
    assert!(store.company_delete("acme").unwrap());
    assert!(!store.company_delete("acme").unwrap());

    assert_eq!(store.company_list().unwrap().iter().map(|c| c.id.clone()).collect::<Vec<_>>(), ["acmeb"]);
    assert_eq!(store.api_key_list().unwrap().iter().map(|k| k.id.clone()).collect::<Vec<_>>(), ["key_acmeb"]);
    assert_eq!(store.usage_list(None, "").unwrap().len(), 1);
    assert_eq!(store.camera_list().unwrap().iter().map(|c| c.id.clone()).collect::<Vec<_>>(), ["acmeb.gate"]);
    assert!(store.watch_check_for("acme", PLATE).unwrap().is_empty(), "the watch list cache is refreshed");
    assert_eq!(store.watch_list().unwrap().len(), 1);
    let left = |sql: &str| -> i64 { conn.query_row(sql, [], |r| r.get(0)).unwrap() };
    assert_eq!(left("SELECT COUNT(*) FROM webhooks"), 2);
    assert_eq!(left("SELECT COUNT(*) FROM webhook_outbox"), 6);
    assert_eq!(left("SELECT COUNT(*) FROM webhook_outbox WHERE endpoint_url = 'wh_a'"), 0);
    assert!(store.get_event("evt_acme").unwrap().is_some(), "events stay");

    // The id is free again only without the old events, and starts empty.
    let again = || store.company_insert(&company("acme", "New"), &key("key_new", "acme", 'c'));
    assert!(in_use(&again().unwrap_err()));
    assert_eq!(store.delete_events_of("acme.").unwrap(), (1, 0, 0));
    store.watch_add(watch("acme", PLATE)).unwrap(); // a late request of the old company
    again().unwrap();
    assert!(store.watch_list_for("acme").unwrap().is_empty());
}

#[test]
fn polling_sees_every_event_once_while_others_are_stored() {
    let dir = TempDir::new("polling");
    let store = Arc::new(open(&dir, 30, 0.0));
    const PER_CAMERA: usize = 300;
    let writers: Vec<_> = ["acme.a", "acme.b", "zeta.a", "gate"]
        .into_iter()
        .map(|cam| {
            let store = Arc::clone(&store);
            std::thread::spawn(move || {
                for i in 0..PER_CAMERA {
                    // Event times are out of order on purpose; the cursor is `seq`.
                    let ts = 1_797_000_000_000 - i as i64;
                    store.insert_event(&mut event(&format!("{cam}-{i}"), cam, ts, PLATE)).unwrap();
                }
            })
        })
        .collect();
    let (mut after, mut seen) = (0, Vec::new());
    let deadline = Instant::now() + Duration::from_secs(60);
    while seen.len() < 2 * PER_CAMERA {
        assert!(Instant::now() < deadline, "only {} events arrived", seen.len());
        let page = store.query_events(&EventQuery { after_seq: Some(after), limit: 7, ..prefix("acme.") }).unwrap();
        assert!(page.len() <= 7 && page.windows(2).all(|w| w[0].seq < w[1].seq), "oldest first");
        assert!(page.iter().all(|e| e.seq > after && e.camera_id.starts_with("acme.")));
        after = page.last().map_or(after, |e| e.seq);
        seen.extend(page.into_iter().map(|e| e.id));
    }
    for w in writers {
        w.join().unwrap();
    }
    assert!(store.query_events(&EventQuery { after_seq: Some(after), ..prefix("acme.") }).unwrap().is_empty());
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 2 * PER_CAMERA, "each event once");
}

/// Every combination of filters, compared with a plain filter over all events; the seeding
/// puts more than 2000 events behind most conditions, so each access path is used.
#[test]
fn pages_match_a_plain_filter_on_every_access_path() {
    let dir = TempDir::new("access-paths");
    let cfg = config(&dir, 0, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    seed(&cfg.db_path, 9_000, |i| {
        let camera = ["acme.a", "acme.b", "gate", "ACME.a"][usize::try_from(i % 4).unwrap()].to_owned();
        let plate = if i % 3 == 0 { PLATE.to_owned() } else { format!("MH12DE{:04}", i % 40) };
        (camera, 1_000 + (i * 7_919) % 9_000, plate, if i % 5 == 0 { "tentative" } else { "confirmed" })
    });
    let all = {
        let mut all: Vec<EventRecord> = Vec::new();
        loop {
            let after = Some(all.last().map_or(0, |e| e.seq));
            let page = store.query_events(&EventQuery { after_seq: after, limit: 500, ..EventQuery::default() }).unwrap();
            if page.is_empty() {
                break all;
            }
            all.extend(page);
        }
    };
    assert_eq!(all.len(), 9_000);
    let plates = [None, Some((PLATE, false)), Some(("MH12DE0007", false)), Some(("MH12*", false)), Some(("MH12DE00O7", true))];
    for camera_prefix in [None, Some("acme."), Some("acme.b")] {
        for camera_id in [None, Some("acme.a")] {
            for plate in plates {
                for (from_ms, to_ms) in [(None, None), (Some(1_500), Some(1_900)), (Some(1_500), Some(9_500))] {
                    for confirmed_only in [false, true] {
                        for (before_seq, after_seq) in [(None, None), (Some(5_000), None), (None, Some(4_000)), (None, Some(8_900)), (Some(5_000), Some(4_000))] {
                            let q = EventQuery {
                                camera_id: camera_id.map(str::to_owned),
                                camera_prefix: camera_prefix.map(str::to_owned),
                                plate: plate.map(|p| p.0.to_owned()),
                                fuzzy: plate.is_some_and(|p| p.1),
                                from_ms,
                                to_ms,
                                confirmed_only,
                                before_seq,
                                after_seq,
                                limit: 60,
                                ..EventQuery::default()
                            };
                            let matches = |e: &&EventRecord| {
                                let text = e.plate_text.as_deref().unwrap_or_default();
                                camera_id.is_none_or(|c| e.camera_id == c)
                                    && camera_prefix.is_none_or(|p| e.camera_id.starts_with(p))
                                    && plate.is_none_or(|(p, fuzzy)| match p.strip_suffix('*') {
                                        Some(start) => text.starts_with(start),
                                        None if fuzzy => anpr_plate::fuzzy_match(text, p, anpr_store::FUZZY_MAX_DISTANCE),
                                        None => text == p,
                                    })
                                    && from_ms.is_none_or(|t| e.ts_ms >= t)
                                    && to_ms.is_none_or(|t| e.ts_ms <= t)
                                    && (!confirmed_only || e.extra["plate_status"] == "confirmed")
                                    && before_seq.is_none_or(|s| e.seq < s)
                                    && after_seq.is_none_or(|s| e.seq > s)
                            };
                            let expected: Vec<i64> = if after_seq.is_some() {
                                all.iter().filter(matches).map(|e| e.seq).take(60).collect()
                            } else {
                                all.iter().rev().filter(matches).map(|e| e.seq).take(60).collect()
                            };
                            let got: Vec<i64> = store.query_events(&q).unwrap().iter().map(|e| e.seq).collect();
                            assert_eq!(got, expected, "{q:?}");
                        }
                    }
                }
            }
        }
    }
    // Statistics: many events (covering index) and few (camera by camera) agree.
    for (from, to) in [(0, i64::MAX), (1_500, 1_900)] {
        let n = all.iter().filter(|e| e.camera_id.starts_with("acme.") && (from..=to).contains(&e.ts_ms)).count();
        let stats = store.stats_for(Some("acme."), from, to).unwrap();
        assert_eq!(stats["totals"]["events"], n);
        assert_eq!(stats["totals"]["cameras"], 2);
        let tentative = all
            .iter()
            .filter(|e| e.camera_id.starts_with("acme.") && (from..=to).contains(&e.ts_ms) && e.extra["plate_status"] == "tentative")
            .count();
        assert_eq!(stats["by_status"]["tentative"], tentative);
    }
}

/// Writes `n` events in one transaction: `row(i)` = camera, time, plate, plate status.
fn seed(db: &std::path::Path, n: i64, row: impl Fn(i64) -> (String, i64, String, &'static str)) {
    let mut conn = rusqlite::Connection::open(db).unwrap();
    let tx = conn.transaction().unwrap();
    {
        let mut st = tx
            .prepare(
                "INSERT INTO events (id, camera_id, ts_ms, ts, plate_text, plate_valid, vehicle_type, extra, created_ms) \
                 VALUES (?1, ?2, ?3, 'x', ?4, 1, 'car', ?5, 0)",
            )
            .unwrap();
        for i in 0..n {
            let (camera, ts, plate, status) = row(i);
            let extra = json!({"plate_status": status, "note": "x".repeat(300)}).to_string();
            st.execute(params![format!("s{i}"), camera, ts, plate, extra]).unwrap();
        }
    }
    tx.commit().unwrap();
}

#[test]
#[ignore = "performance; run with --ignored --nocapture"]
fn a_small_company_is_fast_next_to_many_events_of_others() {
    let dir = TempDir::new("perf");
    let cfg = config(&dir, 0, 0.0);
    let store = Store::open(cfg.clone()).unwrap();
    // 100 events of acme (two cameras) spread evenly over 200,000 of 20 other cameras.
    seed(&cfg.db_path, 200_100, |i| {
        let camera = if i % 2_001 == 1_000 { format!("acme.{}", i / 2_001 % 2) } else { format!("other{}.gate", i % 20) };
        (camera, 1_797_000_000_000 + i * 1_000, format!("KA{:02}AB{:04}", i % 60, i % 10_000), "confirmed")
    });
    let report = |what: &str, f: &dyn Fn() -> usize| {
        let first = Instant::now();
        let n = f();
        let first = first.elapsed();
        let mut times: Vec<Duration> = (0..50)
            .map(|_| {
                let t = Instant::now();
                assert_eq!(f(), n);
                t.elapsed()
            })
            .collect();
        times.sort_unstable();
        println!("{what}: {n} rows, first {first:.2?}, median {:.2?}, slowest {:.2?}", times[25], times[49]);
        times[25]
    };
    let page = |q: EventQuery| store.query_events(&q).unwrap().len();
    let acme = || prefix("acme.");
    let limit = Duration::from_millis(10);
    let quick = [
        report("first page", &|| page(acme())),
        report("polling, nothing new", &|| page(EventQuery { after_seq: Some(200_050), ..acme() })),
        report("polling from the start", &|| page(EventQuery { after_seq: Some(0), ..acme() })),
        report("page of a time range", &|| page(EventQuery { from_ms: Some(1), ..acme() })),
        report("exact plate", &|| page(EventQuery { plate: Some("KA40AB1000".into()), ..acme() })),
        report("fuzzy plate", &|| page(EventQuery { plate: Some("KA40AB1O00".into()), fuzzy: true, ..acme() })),
        report("statistics", &|| {
            usize::try_from(store.stats_for(Some("acme."), 0, i64::MAX).unwrap()["totals"]["events"].as_u64().unwrap()).unwrap()
        }),
        report("prefix in use", &|| usize::from(store.camera_prefix_in_use("nobody.").unwrap())),
        report("database info", &|| store.database_info().unwrap().tables.len()),
    ];
    report("(statistics of everything)", &|| {
        usize::try_from(store.stats(0, i64::MAX).unwrap()["totals"]["events"].as_u64().unwrap()).unwrap()
    });
    assert!(quick.iter().all(|&t| t < limit), "{quick:?}");
}

#[test]
fn ids_of_a_page_are_newest_first() {
    let dir = TempDir::new("merge");
    let store = open(&dir, 0, 0.0);
    for (i, cam) in ["acme.b", "acme.a", "zeta.a", "acme.c", "acme.a", "acme.b"].iter().enumerate() {
        store.insert_event(&mut event(&format!("e{i}"), cam, 1_000, PLATE)).unwrap();
    }
    let page = |limit: u32, before_seq: Option<i64>, after_seq: Option<i64>| {
        let q = EventQuery { limit, before_seq, after_seq, ..prefix("acme.") };
        let events = store.query_events(&q).unwrap();
        ids(&events).join(" ")
    };
    assert_eq!(page(2, None, None), "e5 e4");
    assert_eq!(page(2, Some(5), None), "e3 e1");
    assert_eq!(page(2, Some(2), None), "e0");
    assert_eq!(page(2, None, Some(0)), "e0 e1");
    assert_eq!(page(2, None, Some(2)), "e3 e4");
    assert_eq!(page(9, Some(6), Some(1)), "e1 e3 e4");
}

#[test]
fn the_size_cap_takes_from_whoever_uses_the_most() {
    let dir = TempDir::new("retention-shares");
    let store = open(&dir, 0, 1e-5); // about 10,000 bytes
    let now = now_ms();
    for (id, digit) in [("small", 'a'), ("large", 'b')] {
        store.company_insert(&company(id, id), &key(&format!("key_{id}"), id, digit)).unwrap();
    }
    let save = |camera: &str, age_days: i64, n: usize, bytes: usize| {
        let (id, ts) = (format!("{}_{n}", camera.replace('.', "_")), now - age_days * 86_400_000);
        let mut ev = event(&id, camera, ts, PLATE);
        ev.full_image = Some(store.save_evidence(camera, ts, &id, "full", &vec![1; bytes]).unwrap());
        store.insert_event(&mut ev).unwrap();
    };
    // The oldest pictures are those of a company and of the operator who use little. The
    // operator's cameras may have a dot in the name; that makes no owner of its own.
    for n in 0..2 {
        save("small.gate", 20, n, 1_000);
        save(["gate-1", "north.gate"][n], 15, n, 500);
    }
    for n in 0..8 {
        save("large.a", 9 - n as i64, n, 1_000);
        save("large.b", 9 - n as i64, n, 1_000);
    }
    let report = store.run_retention().unwrap();
    assert_eq!(report["size_cap"]["files_deleted"], 9, "19,000 bytes, at most 10,000: {report}");
    let left = |camera: &str| {
        let q = EventQuery { camera_prefix: Some(camera.into()), limit: 100, ..Default::default() };
        let events = store.query_events(&q).unwrap();
        events.iter().filter(|e| e.full_image.as_deref().is_some_and(|p| store.evidence_path(p).is_some())).count()
    };
    assert_eq!((left("small."), left("gate-1"), left("north.")), (2, 1, 1), "nobody else loses a picture");
    assert_eq!(left("large."), 7, "the newest of the one who uses the most");
}

#[test]
fn many_names_with_a_dot_are_still_one_owner() {
    let dir = TempDir::new("retention-dots");
    let store = open(&dir, 0, 1e-5); // about 10,000 bytes
    store.company_insert(&company("acme", "Acme"), &key("key_acme", "acme", 'a')).unwrap();
    let old = now_ms() - 5 * 86_400_000;
    let save = |camera: &str, n: i64| store.save_evidence(camera, old + n, &format!("evt_{n}"), "full", &[1; 1_000]).unwrap();
    let theirs: Vec<String> = (0..5).map(|n| save("acme.gate", n)).collect();
    for camera in ["north.gate", "south.gate", "east.gate"] {
        (0..5).for_each(|n| drop(save(camera, n)));
    }
    let report = store.run_retention().unwrap();
    assert_eq!(report["size_cap"]["files_deleted"], 10, "20,000 bytes, at most 10,000: {report}");
    assert!(theirs.iter().all(|p| store.evidence_path(p).is_some()), "a company below its half loses nothing");
}

#[test]
fn a_damaged_database_does_not_fill_the_disk() {
    let dir = TempDir::new("retention-damaged");
    let cfg = config(&dir, 30, 1e-5);
    let store = Store::open(cfg.clone()).unwrap();
    let (now, day) = (now_ms(), 86_400_000);
    let save = |store: &Store, n: i64, ts: i64| store.save_evidence("gate", ts, &format!("evt_{n}"), "full", &[1; 1_000]).unwrap();
    let pictures: Vec<String> = (0..20).map(|n| save(&store, n, now - (40 - n) * day)).collect();
    let mut kept = event("evt_kept", "gate", now - 35 * day, PLATE); // seen long ago, stored now
    kept.full_image = Some(save(&store, 99, now - 35 * day));
    store.insert_event(&mut kept).unwrap();
    drop(store);
    let conn = rusqlite::Connection::open(&cfg.db_path).unwrap();
    let page: i64 = conn.query_row("SELECT rootpage FROM sqlite_schema WHERE name = 'idx_events_ts'", [], |r| r.get(0)).unwrap();
    let size: i64 = conn.query_row("PRAGMA page_size", [], |r| r.get(0)).unwrap();
    drop(conn);
    let mut bytes = std::fs::read(&cfg.db_path).unwrap();
    bytes[((page - 1) * size) as usize..(page * size) as usize].fill(0x55);
    std::fs::write(&cfg.db_path, bytes).unwrap();

    let store = Store::open(cfg).unwrap();
    assert!(store.run_retention().is_err(), "the damage is reported");
    let left: Vec<bool> = pictures.iter().map(|p| store.evidence_path(p).is_some()).collect();
    assert_eq!(left.iter().filter(|l| **l).count(), 10, "the limit holds: {left:?}");
    assert!(left[10..].iter().all(|l| *l), "and only the oldest had to go");

    // An event that cannot be stored leaves no pictures behind.
    let mut lost = event("evt_lost", "gate", now, PLATE);
    lost.full_image = Some(save(&store, 100, now));
    assert!(store.insert_event(&mut lost).is_err());
    store.discard_pictures(&lost);
    assert!(store.evidence_path(lost.full_image.as_deref().unwrap()).is_none());
}

#[cfg(windows)]
#[test]
fn pictures_in_use_are_reported_and_deleted_later() {
    use std::os::windows::fs::OpenOptionsExt;
    let dir = TempDir::new("company-locked");
    let store = open(&dir, 30, 0.0);
    let mut ev = event("evt_1", "acme.gate", now_ms(), PLATE);
    ev.full_image = Some(store.save_evidence("acme.gate", ev.ts_ms, "evt_1", "full", b"jpeg").unwrap());
    ev.plate_image = Some(store.save_evidence("acme.gate", ev.ts_ms, "evt_1", "plate", b"jpeg").unwrap());
    store.insert_event_for("acme", &mut ev).unwrap();
    let path = store.evidence_path(ev.full_image.as_deref().unwrap()).unwrap();
    let open = std::fs::OpenOptions::new().read(true).share_mode(1).open(&path).unwrap();
    assert_eq!(store.delete_events_of("acme.").unwrap(), (1, 1, 1), "one is open in another program");
    drop(open);
    assert_eq!(store.delete_events_of("acme.").unwrap(), (0, 1, 0));
    assert!(!path.exists());
}

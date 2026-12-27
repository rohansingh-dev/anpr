//! Settings the operator can change while the server runs. The configuration file gives
//! the first values; changed ones are kept in the database and win over the file.

use anpr_store::Store;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::Config;
use crate::http::{ApiError, ApiResult};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// Days events and pictures are kept; 0 = forever.
    pub retention_days: u32,
    /// Size limit of all pictures in GB; 0 = none.
    pub max_evidence_gb: f64,
    /// Hours between automatic database backups; 0 = none are made.
    pub backup_every_hours: u32,
    /// Automatic backups kept; 0 = all.
    pub backup_keep: u32,
}

const NAMES: [&str; 4] = ["retention_days", "max_evidence_gb", "backup_every_hours", "backup_keep"];

impl Settings {
    pub fn from_config(cfg: &Config) -> Self {
        let s = &cfg.storage;
        Self { retention_days: s.retention_days, max_evidence_gb: s.max_evidence_gb, backup_every_hours: s.backup_every_hours, backup_keep: s.backup_keep }
    }

    /// The file's values with those from the database on top. A stored value that makes no
    /// sense is reported and left out.
    pub fn load(cfg: &Config, store: &Store) -> anyhow::Result<Self> {
        let mut s = Self::from_config(cfg);
        for (name, value) in store.settings()?.iter().filter(|(k, _)| NAMES.contains(&k.as_str())) {
            match s.with(&Map::from_iter([(name.clone(), value.clone())])) {
                Ok(changed) => s = changed,
                Err(e) => tracing::warn!("stored setting {name} is ignored: {e}"),
            }
        }
        Ok(s)
    }

    /// These settings with some values changed; names that are none of them are ignored.
    fn with(self, changes: &Map<String, Value>) -> Result<Self, String> {
        let mut v = serde_json::to_value(self).map_err(|e| e.to_string())?;
        for (name, value) in changes {
            if let Some(old) = v.get_mut(name) {
                *old = value.clone();
            }
        }
        let s: Self = serde_json::from_value(v).map_err(|e| e.to_string())?;
        if s.retention_days > 36_500 || s.backup_every_hours > 8_760 || s.backup_keep > 10_000 {
            return Err("a number is too large (at most 36500 days, 8760 hours, 10000 backups)".into());
        }
        if !(s.max_evidence_gb.is_finite() && (0.0..=1e6).contains(&s.max_evidence_gb)) {
            return Err("max_evidence_gb must be between 0 and 1000000".into());
        }
        Ok(s)
    }

    /// Saves the changed values and puts them to use; `null` goes back to the file's value.
    pub fn change(self, changes: &Map<String, Value>, cfg: &Config, store: &Store) -> ApiResult<Self> {
        let defaults = serde_json::to_value(Self::from_config(cfg)).map_err(ApiError::internal)?;
        if let Some(name) = changes.keys().find(|k| !NAMES.contains(&k.as_str())) {
            return Err(ApiError::invalid(format!("there is no setting {name:?}; settings are {}", NAMES.join(", "))));
        }
        let wanted: Map<String, Value> =
            changes.iter().map(|(k, v)| (k.clone(), if v.is_null() { defaults.get(k).cloned().unwrap_or(Value::Null) } else { v.clone() })).collect();
        let s = self.with(&wanted).map_err(ApiError::invalid)?;
        for (name, value) in changes {
            store.setting_set(name, value)?;
        }
        store.set_retention(s.retention_days, s.max_evidence_gb)?;
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn changes(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn only_sensible_values_are_taken() {
        let s = Settings::from_config(&Config::default());
        let t = s.with(&changes(json!({"retention_days": 7, "x": 1}))).unwrap();
        assert_eq!(t, Settings { retention_days: 7, ..s });
        for bad in [json!({"retention_days": -1}), json!({"retention_days": "7"}), json!({"max_evidence_gb": -2}), json!({"backup_every_hours": 100_000}), json!({"backup_keep": 1.5})] {
            assert!(s.with(&changes(bad.clone())).is_err(), "{bad}");
        }
    }

    #[test]
    fn values_from_the_dashboard_survive_a_restart_and_null_goes_back() {
        let dir = std::env::temp_dir().join(format!("anpr-settings-{}", uuid::Uuid::new_v4().simple()));
        let store = Store::open(anpr_store::StoreConfig { db_path: dir.join("t.db"), evidence_dir: dir.join("e"), ..Default::default() }).unwrap();
        let cfg = Config::default();
        let s = Settings::load(&cfg, &store).unwrap();
        assert_eq!(s, Settings::from_config(&cfg));
        let t = s.change(&changes(json!({"retention_days": 7, "max_evidence_gb": 2.5})), &cfg, &store).unwrap();
        assert_eq!(Settings::load(&cfg, &store).unwrap(), t);
        for refused in [json!({"retention_days": 1, "backup_keep": -1}), json!({"retention_days": 1, "retention_day": 2})] {
            assert!(t.change(&changes(refused), &cfg, &store).is_err());
        }
        assert_eq!(Settings::load(&cfg, &store).unwrap(), t, "a refused change saves nothing");
        let u = t.change(&changes(json!({"retention_days": null})), &cfg, &store).unwrap();
        assert_eq!((u.retention_days, u.max_evidence_gb), (cfg.storage.retention_days, 2.5));
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }
}

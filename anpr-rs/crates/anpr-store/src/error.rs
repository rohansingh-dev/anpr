//! Typed error conditions.

/// Conditions a caller may want to tell apart from plain I/O or database failures.
///
/// [`Store`](crate::Store) methods return `anyhow::Result`; these errors travel inside
/// it and can be recovered with `err.downcast_ref::<StoreError>()`, for example to map
/// [`StoreError::InvalidInput`] to HTTP 422 or [`StoreError::DuplicateEvent`] to 409.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum StoreError {
    /// The database was written by a newer build; opening it could corrupt data.
    #[error(
        "database schema version {found} is newer than the newest version this build \
         supports ({supported}); upgrade the software or restore a backup"
    )]
    SchemaTooNew {
        /// Version found in the database (`PRAGMA user_version`).
        found: i64,
        /// Newest version this build can use.
        supported: i64,
    },
    /// The database carries a schema version this build never wrote.
    #[error("database schema version {0} is not a valid ANPR store version")]
    InvalidSchemaVersion(i64),
    /// An event with this id is already stored.
    #[error("an event with id '{0}' already exists")]
    DuplicateEvent(String),
    /// A company with this id exists, or its id is still used by old cameras or events.
    #[error("the company id '{0}' is already in use")]
    CompanyIdInUse(String),
    /// An argument was rejected; the message says which and why.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}

impl StoreError {
    /// Shorthand for [`StoreError::InvalidInput`].
    pub(crate) fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }
}

//! Helper-process plumbing for `ffmpeg` / `ffprobe`.
//!
//! * no console window on Windows (`CREATE_NO_WINDOW`),
//! * children never outlive the service: [`ChildGuard`] kills and reaps on drop; on Windows
//!   every child is also placed in a kill-on-close job object (the OS kills it even if the
//!   service crashes or is terminated); on Linux the child gets `PR_SET_PDEATHSIG = SIGKILL`,
//! * bounded output capture with deadline and cancellation ([`run_capture`]),
//! * line-oriented, length-bounded stderr reading ([`spawn_line_reader`]).

use std::io::{self, Read};
use std::process::{Child, ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use tracing::{debug, warn};

use crate::error::CameraError;
use crate::mask::Scrubber;

/// Polling interval while waiting for a helper process.
const POLL: Duration = Duration::from_millis(10);
/// How long a killed process gets to be reaped.
pub(crate) const KILL_WAIT: Duration = Duration::from_secs(2);
/// How long output-reader threads get to finish once their process has ended.
const READER_JOIN_WAIT: Duration = Duration::from_secs(2);
/// Stderr bytes kept by [`run_capture`] (the rest is drained and discarded).
const STDERR_CAPTURE: usize = 256 * 1024;
/// Longest stderr line kept by [`spawn_line_reader`]; longer lines are truncated. Generous
/// enough that a URL printed by ffmpeg (which caps URLs at 4 KiB) is never cut before the
/// caller has scrubbed its credentials; callers shorten lines after scrubbing.
const MAX_LINE: usize = 8 * 1024;
/// Longest stderr line kept in error messages and `last_error` (applied after scrubbing).
pub(crate) const MAX_STORED_LINE: usize = 1024;

/// A `Command` for a background media helper: no stdin, no console window, no colours,
/// killed together with this process where the OS supports it. `http_proxy`: see
/// [`CameraConfig::http_proxy`](crate::CameraConfig::http_proxy).
pub(crate) fn helper_command(program: &str, http_proxy: Option<&str>) -> Command {
    let mut cmd = Command::new(program);
    cmd.stdin(Stdio::null()).env("AV_LOG_FORCE_NOCOLOR", "1");
    if let Some(proxy) = http_proxy {
        for name in ["http_proxy", "https_proxy", "all_proxy"] {
            cmd.env(name, proxy);
        }
        // Lists hosts it would go to directly.
        cmd.env_remove("no_proxy");
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        /// `CREATE_NO_WINDOW` process-creation flag.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(target_os = "linux")]
    linux::kill_with_parent(&mut cmd);
    cmd
}

/// Spawns `cmd` and wraps the child in a [`ChildGuard`].
pub(crate) fn spawn(cmd: &mut Command, program: &str) -> Result<ChildGuard, CameraError> {
    let child = cmd.spawn().map_err(|source| CameraError::Spawn {
        program: program.to_owned(),
        source,
    })?;
    #[cfg(windows)]
    windows_job::assign(&child);
    Ok(ChildGuard::new(child))
}

/// Owns a child process; dropping the guard kills the process (if still running) and reaps it.
pub(crate) struct ChildGuard {
    child: Child,
    status: Option<ExitStatus>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child, status: None }
    }

    /// Operating-system process id.
    pub(crate) fn pid(&self) -> u32 {
        self.child.id()
    }

    pub(crate) fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.stdout.take()
    }

    pub(crate) fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.stderr.take()
    }

    /// Non-blocking exit check (the status is cached once known).
    pub(crate) fn try_wait(&mut self) -> Option<ExitStatus> {
        if self.status.is_none() {
            match self.child.try_wait() {
                Ok(status) => self.status = status,
                Err(e) => debug!(pid = self.child.id(), error = %e, "try_wait failed"),
            }
        }
        self.status
    }

    /// Waits up to `timeout` for the process to exit on its own.
    pub(crate) fn wait_timeout(&mut self, timeout: Duration) -> Option<ExitStatus> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.try_wait() {
                return Some(status);
            }
            if Instant::now() >= deadline {
                return None;
            }
            thread::sleep(POLL);
        }
    }

    /// Kills the process if it is still running, then waits up to `timeout` to reap it.
    pub(crate) fn kill_and_reap(&mut self, timeout: Duration) -> Option<ExitStatus> {
        if let Some(status) = self.try_wait() {
            return Some(status);
        }
        if let Err(e) = self.child.kill() {
            debug!(pid = self.child.id(), error = %e, "kill failed (process probably exited)");
        }
        let status = self.wait_timeout(timeout);
        if status.is_none() {
            warn!(pid = self.child.id(), "helper process did not exit after being killed");
        }
        status
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if self.status.is_none() {
            let _ = self.kill_and_reap(KILL_WAIT);
        }
    }
}

/// Output of a finished helper process.
#[derive(Debug)]
pub(crate) struct Captured {
    /// Exit status.
    pub status: ExitStatus,
    /// Captured stdout (at most the requested maximum).
    pub stdout: Vec<u8>,
    /// Captured stderr, credential-scrubbed.
    pub stderr: String,
}

/// Runs `program args`, capturing stdout (up to `max_stdout` bytes) and stderr, with a
/// deadline and a cancellation check polled every 10 ms. The process is killed on timeout,
/// cancellation or stdout overflow; it never outlives this call.
pub(crate) fn run_capture(
    program: &str,
    http_proxy: Option<&str>,
    args: &[String],
    timeout: Duration,
    max_stdout: usize,
    scrubber: &Scrubber,
    cancel: &dyn Fn() -> bool,
) -> Result<Captured, CameraError> {
    let mut cmd = helper_command(program, http_proxy);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = spawn(&mut cmd, program)?;
    let overflow = Arc::new(AtomicBool::new(false));
    let out_reader = child
        .take_stdout()
        .map(|s| spawn_collector("ffmpeg-capture-out", s, max_stdout, Some(Arc::clone(&overflow))))
        .transpose()?;
    let err_reader = child
        .take_stderr()
        .map(|s| spawn_collector("ffmpeg-capture-err", s, STDERR_CAPTURE, None))
        .transpose()?;

    enum Abort {
        Timeout,
        Cancelled,
        Overflow,
    }
    let deadline = Instant::now() + timeout;
    let result = loop {
        if let Some(status) = child.try_wait() {
            break Ok(status);
        }
        if cancel() {
            break Err(Abort::Cancelled);
        }
        if overflow.load(Ordering::Relaxed) {
            break Err(Abort::Overflow);
        }
        if Instant::now() >= deadline {
            break Err(Abort::Timeout);
        }
        thread::sleep(POLL);
    };
    if result.is_err() {
        child.kill_and_reap(KILL_WAIT);
    }
    let stdout = finish_collector(out_reader);
    let stderr = scrubber.scrub(&String::from_utf8_lossy(&finish_collector(err_reader)));
    let name = program_name(program);
    match result {
        Ok(status) => Ok(Captured { status, stdout, stderr }),
        Err(Abort::Cancelled) => Err(CameraError::Cancelled),
        Err(Abort::Overflow) => Err(CameraError::Ffmpeg(format!(
            "{name} produced more than {max_stdout} bytes of output"
        ))),
        Err(Abort::Timeout) => Err(CameraError::Timeout(format!(
            "{name} timed out after {} ms{}",
            timeout.as_millis(),
            tail_suffix(&stderr)
        ))),
    }
}

/// File name of an executable path, for messages.
pub(crate) fn program_name(program: &str) -> &str {
    program.rsplit(['/', '\\']).next().filter(|s| !s.is_empty()).unwrap_or(program)
}

/// `": <last stderr lines>"` or an empty string.
pub(crate) fn tail_suffix(stderr: &str) -> String {
    let tail = last_lines(stderr, 3);
    if tail.is_empty() { String::new() } else { format!(": {tail}") }
}

/// The last `n` non-empty lines of `text` (each at most [`MAX_STORED_LINE`] bytes), joined
/// with `" | "`. ffmpeg ends with one or two that only repeat that the input was not opened;
/// they count when there is nothing else.
pub(crate) fn last_lines(text: &str, n: usize) -> String {
    let all = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let mut lines: Vec<&str> = all.clone().filter(|l| !l.starts_with("Error opening input file")).collect();
    if lines.is_empty() {
        lines = all.collect();
    }
    lines[lines.len().saturating_sub(n)..]
        .iter()
        .map(|line| clip(line, MAX_STORED_LINE))
        .collect::<Vec<_>>()
        .join(" | ")
}

/// `text` cut to at most `max` bytes at a character boundary, with `...` marking a cut.
pub(crate) fn clip(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let mut cut = max.saturating_sub(3);
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}...", &text[..cut])
}

fn spawn_collector<R: Read + Send + 'static>(
    name: &str,
    mut reader: R,
    cap: usize,
    overflow: Option<Arc<AtomicBool>>,
) -> Result<JoinHandle<Vec<u8>>, CameraError> {
    thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            let mut out = Vec::new();
            let mut chunk = vec![0u8; 64 * 1024];
            loop {
                match reader.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        let room = cap.saturating_sub(out.len());
                        if n > room {
                            // Keep draining (a full pipe would block the child) but discard.
                            out.extend_from_slice(&chunk[..room]);
                            if let Some(flag) = &overflow {
                                flag.store(true, Ordering::Relaxed);
                            }
                        } else {
                            out.extend_from_slice(&chunk[..n]);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            out
        })
        .map_err(CameraError::Io)
}

fn finish_collector(handle: Option<JoinHandle<Vec<u8>>>) -> Vec<u8> {
    let Some(handle) = handle else {
        return Vec::new();
    };
    join_bounded(handle, READER_JOIN_WAIT).unwrap_or_default()
}

/// Waits up to `wait` for the thread behind `handle` to finish; `true` when it has.
pub(crate) fn wait_finished<T>(handle: &JoinHandle<T>, wait: Duration) -> bool {
    let deadline = Instant::now() + wait;
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(5));
    }
    true
}

/// Joins `handle` if it finishes within `wait`; otherwise detaches it and returns `None`.
pub(crate) fn join_bounded<T>(handle: JoinHandle<T>, wait: Duration) -> Option<T> {
    if !wait_finished(&handle, wait) {
        warn!(thread = handle.thread().name().unwrap_or("?"), "helper thread did not finish; detaching it");
        return None;
    }
    handle.join().ok()
}

/// Reads `reader` line by line (split on `\n` and `\r`, lines truncated to 8 KiB, empty lines
/// skipped) on a new thread, calling `on_line` for each trimmed line until EOF.
pub(crate) fn spawn_line_reader<R, F>(name: String, mut reader: R, mut on_line: F) -> io::Result<JoinHandle<()>>
where
    R: Read + Send + 'static,
    F: FnMut(&str) + Send + 'static,
{
    thread::Builder::new().name(name).spawn(move || {
        let mut chunk = [0u8; 4096];
        let mut line: Vec<u8> = Vec::with_capacity(256);
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    for &byte in &chunk[..n] {
                        if byte == b'\n' || byte == b'\r' {
                            emit_line(&mut line, &mut on_line);
                        } else if line.len() < MAX_LINE {
                            line.push(byte);
                        }
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        emit_line(&mut line, &mut on_line);
    })
}

fn emit_line<F: FnMut(&str)>(line: &mut Vec<u8>, on_line: &mut F) {
    if !line.is_empty() {
        let text = String::from_utf8_lossy(line);
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            on_line(trimmed);
        }
        line.clear();
    }
}

/// Linux: deliver SIGKILL to the helper when the thread that spawned it dies (including a
/// crash or `kill -9` of the service), so ffmpeg can never be orphaned.
#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{c_int, c_ulong};
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    const PR_SET_PDEATHSIG: c_int = 1;
    const SIGKILL: c_ulong = 9;

    unsafe extern "C" {
        fn prctl(option: c_int, ...) -> c_int;
    }

    pub(super) fn kill_with_parent(cmd: &mut Command) {
        let hook = || -> std::io::Result<()> {
            // SAFETY: prctl(PR_SET_PDEATHSIG) only changes an attribute of the calling (child)
            // process, is async-signal-safe and touches no memory of ours.
            unsafe { prctl(PR_SET_PDEATHSIG, SIGKILL) };
            Ok(())
        };
        // SAFETY: the hook runs between fork and exec; it performs a single async-signal-safe
        // system call and neither allocates nor takes locks.
        unsafe { cmd.pre_exec(hook) };
    }
}

/// Windows: a process-wide job object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. Every helper
/// is assigned to it; the job handle is only closed by the OS when this process exits (however
/// it exits), which terminates all helpers still running.
#[cfg(windows)]
mod windows_job {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use std::sync::OnceLock;

    use tracing::debug;

    type Handle = *mut c_void;

    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    /// `JobObjectExtendedLimitInformation` information class.
    const EXTENDED_LIMIT_INFORMATION: i32 = 9;

    /// `JOBOBJECT_BASIC_LIMIT_INFORMATION`.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)] // fields exist for the C layout
    struct BasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    /// `IO_COUNTERS`.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)] // fields exist for the C layout
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    /// `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)] // fields exist for the C layout
    struct ExtendedLimitInformation {
        basic: BasicLimitInformation,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *const c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        fn CloseHandle(handle: Handle) -> i32;
    }

    struct Job(Handle);
    // SAFETY: a job-object handle is a process-wide kernel handle; it may be used from any thread.
    unsafe impl Send for Job {}
    // SAFETY: as above; the handle is never mutated after creation.
    unsafe impl Sync for Job {}

    static JOB: OnceLock<Option<Job>> = OnceLock::new();

    fn create_job() -> Option<Job> {
        // SAFETY: null security attributes and a null name are valid arguments.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            debug!(error = %io::Error::last_os_error(), "CreateJobObjectW failed");
            return None;
        }
        let mut info = ExtendedLimitInformation::default();
        info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let len = u32::try_from(std::mem::size_of::<ExtendedLimitInformation>()).unwrap_or(u32::MAX);
        // SAFETY: `info` is a fully initialised JOBOBJECT_EXTENDED_LIMIT_INFORMATION and `len`
        // is its exact size; the handle was checked above.
        let ok = unsafe {
            SetInformationJobObject(handle, EXTENDED_LIMIT_INFORMATION, std::ptr::from_ref(&info).cast(), len)
        };
        if ok == 0 {
            debug!(error = %io::Error::last_os_error(), "SetInformationJobObject failed");
            // SAFETY: `handle` is a valid handle owned by this function.
            unsafe { CloseHandle(handle) };
            return None;
        }
        Some(Job(handle))
    }

    /// Best effort: on failure the child is still killed by its `ChildGuard`.
    pub(super) fn assign(child: &Child) {
        let Some(job) = JOB.get_or_init(create_job).as_ref() else {
            return;
        };
        // SAFETY: both handles are valid for the duration of the call (the child handle is
        // owned by `child`, the job handle lives for the whole process).
        let ok = unsafe { AssignProcessToJobObject(job.0, child.as_raw_handle()) };
        if ok == 0 {
            debug!(error = %io::Error::last_os_error(), "could not add helper process to the kill-on-close job");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ffmpeg_args(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn helpers_for_messages() {
        assert_eq!(program_name("C:/tools/ffmpeg.exe"), "ffmpeg.exe");
        assert_eq!(program_name(r"C:\tools\ffprobe.exe"), "ffprobe.exe");
        assert_eq!(program_name("ffmpeg"), "ffmpeg");
        assert_eq!(last_lines("a\n\n b \nc\nd\n", 3), "b | c | d");
        let repeated = "Error opening input file x.\nError opening input files: no";
        assert_eq!(last_lines(&format!("a\nb\n{repeated}"), 2), "a | b");
        assert_eq!(last_lines(repeated, 1), "Error opening input files: no");
        let long = last_lines(&format!("{}\nend", "y".repeat(5000)), 2);
        assert_eq!(long.len(), MAX_STORED_LINE + " | end".len(), "{long}");
        assert_eq!(clip("short", 10), "short");
        assert_eq!(clip("abcdefghij", 8), "abcde...");
        assert_eq!(clip("\u{e9}\u{e9}\u{e9}\u{e9}", 6), "\u{e9}...", "cuts at a char boundary");
        assert_eq!(tail_suffix(""), "");
        assert_eq!(tail_suffix("boom\n"), ": boom");
    }

    #[test]
    fn line_reader_splits_and_bounds_lines() {
        let input = format!("first\r\nsecond\rthird\n\n{}\nlast-without-newline", "x".repeat(MAX_LINE + 5000));
        let lines = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let sink = Arc::clone(&lines);
        let handle = spawn_line_reader("test-lines".into(), io::Cursor::new(input.into_bytes()), move |l| {
            sink.lock().push(l.to_owned());
        })
        .unwrap_or_else(|e| panic!("spawn: {e}"));
        assert!(join_bounded(handle, Duration::from_secs(5)).is_some());
        let lines = lines.lock();
        assert_eq!(lines.len(), 5, "{lines:?}");
        assert_eq!(lines[0], "first");
        assert_eq!(lines[2], "third");
        assert_eq!(lines[3].len(), MAX_LINE);
        assert_eq!(lines[4], "last-without-newline");
    }

    #[test]
    fn missing_program_is_a_spawn_error() {
        let err = run_capture(
            "anpr-definitely-missing-binary",
            None,
            &ffmpeg_args(&["-version"]),
            Duration::from_secs(5),
            1024,
            &Scrubber::default(),
            &|| false,
        );
        match err {
            Err(CameraError::Spawn { program, source }) => {
                assert_eq!(program, "anpr-definitely-missing-binary");
                assert_eq!(source.kind(), io::ErrorKind::NotFound);
            }
            other => panic!("expected a spawn error, got {other:?}"),
        }
    }
}

// AnprService.cs - Windows service host for anpr.exe.
//
// Why: anpr.exe is a console program; the Windows Service Control Manager (SCM)
// only runs executables that implement the service protocol. This small host
// implements it and supervises anpr.exe. install-service.ps1 compiles it with the
// C# compiler that ships with .NET Framework 4.x (built into Windows 10/11 and
// Windows Server 2016+), so no third-party wrapper (NSSM, WinSW, ...) is needed.
// The code is C# 5 (the language level of Windows PowerShell 5.1's Add-Type).
//
// What it does:
//   * SCM integration: start, stop, shutdown; Application Event Log entries.
//   * Starts anpr.exe with the configured arguments and working directory, the
//     environment from an env file (KEY=VALUE lines, re-read before every start)
//     and extra PATH entries (e.g. a bundled ffmpeg directory).
//   * Restarts anpr.exe whenever it exits: exponential backoff 1 s .. 60 s,
//     reset after 5 minutes of uninterrupted running. It never gives up.
//   * Places anpr.exe in a Job Object with KILL_ON_JOB_CLOSE: the whole process
//     tree (ffmpeg children) dies with the host, so no orphaned RTSP sessions.
//   * Graceful stop: Ctrl+C to anpr.exe's (hidden) console, hard kill after
//     StopTimeoutMs.
//   * stdout/stderr of anpr.exe -> rotating files anpr.log, anpr.1.log, ...
//
// Settings (written by install-service.ps1):
//   HKLM\SYSTEM\CurrentControlSet\Services\<service>\Parameters
//     Application    REG_SZ     full path of anpr.exe                (required)
//     AppParameters  REG_SZ     command line arguments
//     AppDirectory   REG_SZ     working directory  (default: folder of anpr.exe)
//     LogDirectory   REG_SZ     log folder         (default: AppDirectory\logs)
//     EnvFile        REG_SZ     optional KEY=VALUE file (secrets, ACL-protected)
//     ExtraPath      REG_SZ     ';'-separated folders prepended to PATH
//     StopTimeoutMs  REG_DWORD  graceful stop timeout (default 20000)
//     MaxLogMB       REG_DWORD  rotate the log at this size (default 20)
//     MaxLogFiles    REG_DWORD  files kept including the current one (default 5)
//
// Interactive test without installing a service:
//   anpr-service.exe --console --exe C:\path\anpr.exe --args "serve -c C:\path\anpr.toml"
//       [--workdir DIR] [--log-dir DIR] [--env-file FILE] [--extra-path DIRS]
//       [--stop-timeout-ms N] [--stop-after SECONDS]
//   Ctrl+C stops it (anpr.exe gets Ctrl+C, then is killed after the timeout).

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.ServiceProcess;
using System.Text;
using System.Threading;
using Microsoft.Win32;

namespace Anpr.ServiceHost
{
    /// <summary>Settings for one supervised program.</summary>
    internal sealed class HostSettings
    {
        public string Application;
        public string Arguments = "";
        public string WorkingDirectory;
        public string LogDirectory;
        public string EnvFile;
        public string ExtraPath;
        public int StopTimeoutMs = 20000;
        public long MaxLogBytes = 20L * 1024 * 1024;
        public int MaxLogFiles = 5;
        public int StopAfterSeconds;

        /// <summary>Reads Services\&lt;name&gt;\Parameters from the registry.</summary>
        public static HostSettings FromRegistry(string serviceName)
        {
            string path = @"SYSTEM\CurrentControlSet\Services\" + serviceName + @"\Parameters";
            HostSettings s = new HostSettings();
            using (RegistryKey key = Registry.LocalMachine.OpenSubKey(path))
            {
                if (key == null)
                {
                    throw new InvalidOperationException("registry key HKLM\\" + path + " is missing; re-run install-service.ps1");
                }
                s.Application = key.GetValue("Application") as string;
                s.Arguments = (key.GetValue("AppParameters") as string) ?? "";
                s.WorkingDirectory = key.GetValue("AppDirectory") as string;
                s.LogDirectory = key.GetValue("LogDirectory") as string;
                s.EnvFile = key.GetValue("EnvFile") as string;
                s.ExtraPath = key.GetValue("ExtraPath") as string;
                object v = key.GetValue("StopTimeoutMs");
                if (v is int) { s.StopTimeoutMs = (int)v; }
                v = key.GetValue("MaxLogMB");
                if (v is int) { s.MaxLogBytes = (long)(int)v * 1024 * 1024; }
                v = key.GetValue("MaxLogFiles");
                if (v is int) { s.MaxLogFiles = (int)v; }
            }
            s.Normalise();
            return s;
        }

        /// <summary>Parses the --console command line.</summary>
        public static HostSettings FromArgs(string[] args)
        {
            HostSettings s = new HostSettings();
            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                if (a == "--console") { continue; }
                if (i + 1 >= args.Length) { throw new ArgumentException("missing value for " + a); }
                string v = args[++i];
                switch (a)
                {
                    case "--exe": s.Application = v; break;
                    case "--args": s.Arguments = v; break;
                    case "--workdir": s.WorkingDirectory = v; break;
                    case "--log-dir": s.LogDirectory = v; break;
                    case "--env-file": s.EnvFile = v; break;
                    case "--extra-path": s.ExtraPath = v; break;
                    case "--stop-timeout-ms": s.StopTimeoutMs = ParseInt(a, v); break;
                    case "--stop-after": s.StopAfterSeconds = ParseInt(a, v); break;
                    default: throw new ArgumentException("unknown option " + a);
                }
            }
            s.Normalise();
            return s;
        }

        private static int ParseInt(string name, string value)
        {
            int n;
            if (!int.TryParse(value, out n) || n < 0) { throw new ArgumentException(name + " needs a non-negative integer"); }
            return n;
        }

        private void Normalise()
        {
            if (string.IsNullOrEmpty(Application)) { throw new ArgumentException("the program path (Application / --exe) is not set"); }
            Application = Path.GetFullPath(Application);
            if (!File.Exists(Application)) { throw new FileNotFoundException("program not found: " + Application); }
            if (string.IsNullOrEmpty(WorkingDirectory)) { WorkingDirectory = Path.GetDirectoryName(Application); }
            if (string.IsNullOrEmpty(LogDirectory)) { LogDirectory = Path.Combine(WorkingDirectory, "logs"); }
            if (Arguments == null) { Arguments = ""; }
            StopTimeoutMs = Math.Max(1000, Math.Min(StopTimeoutMs, 300000));
            MaxLogBytes = Math.Max(1L * 1024 * 1024, MaxLogBytes);
            MaxLogFiles = Math.Max(1, Math.Min(MaxLogFiles, 100));
        }

        /// <summary>One-line description for the log (never includes env values).</summary>
        public string Describe()
        {
            return string.Format("program=\"{0}\" args=\"{1}\" workdir=\"{2}\" logs=\"{3}\" envfile=\"{4}\" stopTimeoutMs={5}",
                Application, Arguments, WorkingDirectory, LogDirectory, EnvFile ?? "", StopTimeoutMs);
        }
    }

    /// <summary>Thread-safe, size-rotated UTF-8 log file.</summary>
    internal sealed class RotatingLog : IDisposable
    {
        private readonly object gate = new object();
        private readonly string directory;
        private readonly string baseName;
        private readonly long maxBytes;
        private readonly int maxFiles;
        private StreamWriter writer;
        private long size;
        private bool disposed;
        // After a failed rotation (a reader holds a log file open) or a failed open
        // (disk full, permissions), retry after a pause instead of on every line.
        private DateTime nextRotateUtc = DateTime.MinValue;
        private DateTime nextOpenUtc = DateTime.MinValue;

        /// <summary>Also echo lines to the console (interactive mode).</summary>
        public bool Echo;

        public RotatingLog(string directory, string baseName, long maxBytes, int maxFiles)
        {
            this.directory = directory;
            this.baseName = baseName;
            this.maxBytes = maxBytes;
            this.maxFiles = maxFiles;
            Directory.CreateDirectory(directory);
            Open();
        }

        private string PathFor(int index)
        {
            return index == 0
                ? Path.Combine(directory, baseName + ".log")
                : Path.Combine(directory, baseName + "." + index + ".log");
        }

        private void Open()
        {
            FileStream fs = new FileStream(PathFor(0), FileMode.Append, FileAccess.Write,
                FileShare.ReadWrite | FileShare.Delete);
            writer = new StreamWriter(fs, new UTF8Encoding(false));
            writer.AutoFlush = true;
            size = fs.Length;
        }

        private void Rotate()
        {
            writer.Dispose();
            writer = null;
            bool rotated = false;
            try
            {
                string oldest = PathFor(maxFiles - 1);
                if (maxFiles > 1 && File.Exists(oldest)) { File.Delete(oldest); }
                for (int i = maxFiles - 2; i >= 0; i--)
                {
                    string src = PathFor(i);
                    if (File.Exists(src)) { File.Move(src, PathFor(i + 1)); }
                }
                if (maxFiles == 1) { File.Delete(PathFor(0)); }
                rotated = true;
            }
            catch (IOException) { /* a reader holds a file open: keep appending */ }
            catch (UnauthorizedAccessException) { }
            nextRotateUtc = rotated ? DateTime.MinValue : DateTime.UtcNow.AddMinutes(1);
            Open();
        }

        /// <summary>Writes one line; never throws (a full disk must not stop the service).</summary>
        public void Write(string line)
        {
            lock (gate)
            {
                if (Echo)
                {
                    try { Console.WriteLine(line); } catch (Exception) { Echo = false; }
                }
                if (disposed) { return; }
                try
                {
                    if (writer == null)
                    {
                        if (DateTime.UtcNow < nextOpenUtc) { return; }
                        Open();
                    }
                    string text = line + "\r\n";
                    writer.Write(text);
                    size += Encoding.UTF8.GetByteCount(text);
                    if (size >= maxBytes && DateTime.UtcNow >= nextRotateUtc) { Rotate(); }
                }
                catch (Exception)
                {
                    // Disk full, permissions, file locked exclusively: drop the line,
                    // close the file and try to reopen it in a minute.
                    if (writer != null)
                    {
                        try { writer.Dispose(); } catch (Exception) { }
                        writer = null;
                    }
                    nextOpenUtc = DateTime.UtcNow.AddMinutes(1);
                }
            }
        }

        /// <summary>Timestamped message from the host itself.</summary>
        public void Info(string message)
        {
            Write(Program.Timestamp() + " [anpr-service] " + message);
        }

        public void Dispose()
        {
            lock (gate)
            {
                disposed = true;
                if (writer != null)
                {
                    try { writer.Dispose(); } catch (Exception) { }
                    writer = null;
                }
            }
        }
    }

    internal static class NativeMethods
    {
        public const int JobObjectExtendedLimitInformation = 9;
        public const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000;
        public const uint CTRL_C_EVENT = 0;

        [StructLayout(LayoutKind.Sequential)]
        public struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct IO_COUNTERS
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        public static extern IntPtr CreateJobObject(IntPtr jobAttributes, string name);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool SetInformationJobObject(IntPtr job, int infoClass, IntPtr info, uint length);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool TerminateJobObject(IntPtr job, uint exitCode);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool CloseHandle(IntPtr handle);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool AttachConsole(uint processId);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool FreeConsole();

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool SetConsoleCtrlHandler(IntPtr handler, bool add);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool GenerateConsoleCtrlEvent(uint ctrlEvent, uint processGroupId);
    }

    /// <summary>Starts, watches and restarts the program; stops it gracefully.</summary>
    internal sealed class Supervisor
    {
        private static readonly object ConsoleGate = new object();

        private readonly HostSettings settings;
        private readonly RotatingLog log;
        private readonly EventLog eventLog;
        private readonly ManualResetEvent stopEvent = new ManualResetEvent(false);
        private readonly object procGate = new object();
        private Process child;
        private volatile IntPtr job = IntPtr.Zero;
        private Thread thread;
        private bool stopping;

        public Supervisor(HostSettings settings, RotatingLog log, EventLog eventLog)
        {
            this.settings = settings;
            this.log = log;
            this.eventLog = eventLog;
        }

        public void Start()
        {
            job = CreateKillOnCloseJob();
            if (job == IntPtr.Zero)
            {
                log.Info("warning: could not create a job object (error " + Marshal.GetLastWin32Error() + "); child processes may outlive the service");
            }
            thread = new Thread(Run);
            thread.IsBackground = true;
            thread.Name = "anpr-supervisor";
            thread.Start();
        }

        private void Run()
        {
            TimeSpan backoff = TimeSpan.FromSeconds(1);
            while (true)
            {
                DateTime started = DateTime.UtcNow;
                string outcome;
                Process p = null;
                try
                {
                    lock (procGate)
                    {
                        if (stopping) { return; }
                        p = Launch();
                        child = p;
                    }
                    // WaitForExit(int) returns when the process exits; the parameterless
                    // overload would also wait for EOF on the output pipes, which an
                    // orphaned grandchild could hold open indefinitely.
                    while (!p.WaitForExit(1000)) { }
                    outcome = "exited with code " + p.ExitCode;
                    // Kill leftovers of its process tree (e.g. ffmpeg), then drain the
                    // remaining output lines (EOF arrives once every writer is gone).
                    if (TerminateTree()) { p.WaitForExit(); }
                }
                catch (Exception ex)
                {
                    outcome = "could not be started: " + ex.Message;
                }
                bool disposeNow;
                lock (procGate)
                {
                    child = null;
                    disposeNow = !stopping;
                    if (stopping) { return; }
                }
                if (disposeNow && p != null) { p.Dispose(); }

                TimeSpan ran = DateTime.UtcNow - started;
                if (ran > TimeSpan.FromMinutes(5)) { backoff = TimeSpan.FromSeconds(1); }
                string msg = string.Format(CultureInfo.InvariantCulture, "{0} {1} after {2:F0} s; restarting in {3:F0} s",
                    Path.GetFileName(settings.Application), outcome, ran.TotalSeconds, backoff.TotalSeconds);
                log.Info(msg);
                WriteEvent(msg, EventLogEntryType.Warning);
                if (stopEvent.WaitOne(backoff)) { return; }
                backoff = TimeSpan.FromSeconds(Math.Min(60.0, backoff.TotalSeconds * 2));
            }
        }

        private Process Launch()
        {
            ProcessStartInfo psi = new ProcessStartInfo(settings.Application, settings.Arguments);
            psi.UseShellExecute = false;
            // CREATE_NO_WINDOW: the child gets its own hidden console, which is
            // what Ctrl+C is later sent to (never to a console shared with us).
            psi.CreateNoWindow = true;
            psi.WorkingDirectory = settings.WorkingDirectory;
            psi.RedirectStandardInput = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;

            Dictionary<string, string> env = ReadEnvFile(settings.EnvFile);
            foreach (KeyValuePair<string, string> kv in env)
            {
                psi.EnvironmentVariables[kv.Key] = kv.Value;
            }
            // The log goes to a file: plain text unless the env file says otherwise.
            if (!psi.EnvironmentVariables.ContainsKey("NO_COLOR"))
            {
                psi.EnvironmentVariables["NO_COLOR"] = "1";
            }
            if (!string.IsNullOrEmpty(settings.ExtraPath))
            {
                string current = psi.EnvironmentVariables["PATH"] ?? "";
                psi.EnvironmentVariables["PATH"] = settings.ExtraPath.TrimEnd(';') + ";" + current;
            }

            Process p = new Process();
            p.StartInfo = psi;
            p.OutputDataReceived += (sender, e) => { if (e.Data != null) { log.Write(e.Data); } };
            p.ErrorDataReceived += (sender, e) => { if (e.Data != null) { log.Write(e.Data); } };
            if (!p.Start()) { throw new InvalidOperationException("Process.Start returned false"); }
            if (job != IntPtr.Zero && !NativeMethods.AssignProcessToJobObject(job, p.Handle))
            {
                log.Info("warning: AssignProcessToJobObject failed (error " + Marshal.GetLastWin32Error() + ")");
            }
            p.StandardInput.Close();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            string keys = env.Count == 0 ? "none" : string.Join(",", new List<string>(env.Keys).ToArray());
            log.Info("started pid " + p.Id + " (env file keys: " + keys + ")");
            return p;
        }

        /// <summary>Stops the program: Ctrl+C, wait, then kill the whole tree.</summary>
        public void Stop(int timeoutMs)
        {
            Process p;
            lock (procGate)
            {
                stopping = true;
                p = child;
            }
            stopEvent.Set();
            if (p != null)
            {
                bool exited = false;
                try
                {
                    if (p.HasExited)
                    {
                        exited = true;
                    }
                    else if (SendCtrlC(p.Id))
                    {
                        log.Info("sent Ctrl+C to pid " + p.Id + ", waiting up to " + timeoutMs + " ms");
                        exited = p.WaitForExit(timeoutMs);
                    }
                    else
                    {
                        log.Info("could not deliver Ctrl+C (error " + Marshal.GetLastWin32Error() + ")");
                    }
                }
                catch (InvalidOperationException) { exited = true; }
                catch (System.ComponentModel.Win32Exception ex) { log.Info("stop: " + ex.Message); }
                if (exited)
                {
                    log.Info(Path.GetFileName(settings.Application) + " stopped gracefully");
                }
                else
                {
                    log.Info("graceful stop timed out; terminating the process tree");
                    if (!TerminateTree())
                    {
                        try { p.Kill(); } catch (Exception ex) { log.Info("kill: " + ex.Message); }
                    }
                }
            }
            bool joined = thread == null || thread.Join(timeoutMs + 5000);
            if (!joined)
            {
                log.Info("warning: supervisor thread did not finish in time");
            }
            if (job != IntPtr.Zero)
            {
                TerminateTree(); // leftovers such as ffmpeg children
                if (joined)
                {
                    NativeMethods.CloseHandle(job);
                    job = IntPtr.Zero;
                }
            }
        }

        /// <summary>Terminates every process in the job; false when there is no job.</summary>
        private bool TerminateTree()
        {
            IntPtr h = job;
            return h != IntPtr.Zero && NativeMethods.TerminateJobObject(h, 1);
        }

        private static bool SendCtrlC(int pid)
        {
            lock (ConsoleGate)
            {
                NativeMethods.FreeConsole();
                if (!NativeMethods.AttachConsole((uint)pid)) { return false; }
                try
                {
                    // Ignore Ctrl+C in this process (never restored: no child is
                    // started after a stop request), then raise it on the console.
                    NativeMethods.SetConsoleCtrlHandler(IntPtr.Zero, true);
                    return NativeMethods.GenerateConsoleCtrlEvent(NativeMethods.CTRL_C_EVENT, 0);
                }
                finally
                {
                    NativeMethods.FreeConsole();
                }
            }
        }

        private static IntPtr CreateKillOnCloseJob()
        {
            IntPtr handle = NativeMethods.CreateJobObject(IntPtr.Zero, null);
            if (handle == IntPtr.Zero) { return IntPtr.Zero; }
            NativeMethods.JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = new NativeMethods.JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
            info.BasicLimitInformation.LimitFlags = NativeMethods.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            int length = Marshal.SizeOf(typeof(NativeMethods.JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
            IntPtr buffer = Marshal.AllocHGlobal(length);
            try
            {
                Marshal.StructureToPtr(info, buffer, false);
                if (!NativeMethods.SetInformationJobObject(handle, NativeMethods.JobObjectExtendedLimitInformation, buffer, (uint)length))
                {
                    NativeMethods.CloseHandle(handle);
                    return IntPtr.Zero;
                }
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
            return handle;
        }

        /// <summary>KEY=VALUE lines; '#' comments, blank lines, optional quotes and 'export '.</summary>
        internal static Dictionary<string, string> ReadEnvFile(string path)
        {
            Dictionary<string, string> result = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) { return result; }
            foreach (string raw in File.ReadAllLines(path))
            {
                string line = raw.Trim();
                if (line.Length == 0 || line[0] == '#') { continue; }
                if (line.StartsWith("export ", StringComparison.Ordinal)) { line = line.Substring(7).TrimStart(); }
                int eq = line.IndexOf('=');
                if (eq <= 0) { continue; }
                string key = line.Substring(0, eq).Trim();
                string value = line.Substring(eq + 1).Trim();
                if (value.Length >= 2 &&
                    ((value[0] == '"' && value[value.Length - 1] == '"') || (value[0] == '\'' && value[value.Length - 1] == '\'')))
                {
                    value = value.Substring(1, value.Length - 2);
                }
                if (key.Length > 0) { result[key] = value; }
            }
            return result;
        }

        private void WriteEvent(string message, EventLogEntryType type)
        {
            if (eventLog == null) { return; }
            try { eventLog.WriteEntry(message, type); }
            catch (Exception) { /* event source not registered or log full: the file log has it */ }
        }
    }

    /// <summary>The Windows service.</summary>
    internal sealed class AnprService : ServiceBase
    {
        private HostSettings settings;
        private RotatingLog log;
        private Supervisor supervisor;

        public AnprService(string name)
        {
            ServiceName = name;
            CanStop = true;
            CanShutdown = true;
            CanPauseAndContinue = false;
            AutoLog = true;
        }

        protected override void OnStart(string[] args)
        {
            settings = HostSettings.FromRegistry(ServiceName);
            Program.CrashLogPath = Path.Combine(settings.LogDirectory, "anpr-service-crash.log");
            log = new RotatingLog(settings.LogDirectory, "anpr", settings.MaxLogBytes, settings.MaxLogFiles);
            log.Info("service starting: " + settings.Describe());
            supervisor = new Supervisor(settings, log, EventLog);
            supervisor.Start();
        }

        protected override void OnStop()
        {
            int timeout = settings != null ? settings.StopTimeoutMs : 20000;
            RequestAdditionalTime(timeout + 15000);
            StopAll(timeout);
        }

        protected override void OnShutdown()
        {
            // Windows gives services only a few seconds at system shutdown.
            int timeout = settings != null ? Math.Min(settings.StopTimeoutMs, 4000) : 4000;
            StopAll(timeout);
        }

        private void StopAll(int timeoutMs)
        {
            if (supervisor != null) { supervisor.Stop(timeoutMs); supervisor = null; }
            if (log != null) { log.Info("service stopped"); log.Dispose(); log = null; }
        }
    }

    internal static class Program
    {
        private const string Usage =
            "anpr-service.exe is the Windows service host for anpr.exe (installed by install-service.ps1).\r\n" +
            "Interactive test:\r\n" +
            "  anpr-service.exe --console --exe C:\\path\\anpr.exe --args \"serve -c C:\\path\\anpr.toml\"\r\n" +
            "      [--workdir DIR] [--log-dir DIR] [--env-file FILE] [--extra-path DIRS]\r\n" +
            "      [--stop-timeout-ms N] [--stop-after SECONDS]";

        /// <summary>Where unhandled exceptions are appended (set once the log folder is known).</summary>
        internal static volatile string CrashLogPath;

        /// <summary>UTC ISO-8601 timestamp, culture independent.</summary>
        internal static string Timestamp()
        {
            return DateTime.UtcNow.ToString("yyyy'-'MM'-'dd'T'HH':'mm':'ss'.'fff'Z'", CultureInfo.InvariantCulture);
        }

        public static int Main(string[] args)
        {
            bool console = args.Length > 0 && args[0] == "--console";
            string name = (!console && args.Length > 0) ? args[0] : "anpr";
            AppDomain.CurrentDomain.UnhandledException += (sender, e) =>
            {
                string text = "anpr-service crashed: " + e.ExceptionObject;
                string crashLog = CrashLogPath;
                if (crashLog != null)
                {
                    try { File.AppendAllText(crashLog, Timestamp() + " " + text + "\r\n"); } catch (Exception) { }
                }
                // The event source (= service name) is registered by install-service.ps1.
                try { EventLog.WriteEntry(name, text, EventLogEntryType.Error); } catch (Exception) { }
            };

            if (console)
            {
                return RunConsole(args);
            }
            if (Environment.UserInteractive)
            {
                Console.Error.WriteLine(Usage);
                return 2;
            }
            ServiceBase.Run(new AnprService(name));
            return 0;
        }

        private static int RunConsole(string[] args)
        {
            HostSettings settings;
            try
            {
                settings = HostSettings.FromArgs(args);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("error: " + ex.Message);
                Console.Error.WriteLine(Usage);
                return 2;
            }
            CrashLogPath = Path.Combine(settings.LogDirectory, "anpr-service-crash.log");
            using (RotatingLog log = new RotatingLog(settings.LogDirectory, "anpr", settings.MaxLogBytes, settings.MaxLogFiles))
            {
                log.Echo = true;
                log.Info("console mode: " + settings.Describe());
                ManualResetEvent done = new ManualResetEvent(false);
                ConsoleCancelEventHandler onCancel = (sender, e) => { e.Cancel = true; done.Set(); };
                Console.CancelKeyPress += onCancel;
                Supervisor supervisor = new Supervisor(settings, log, null);
                supervisor.Start();
                if (settings.StopAfterSeconds > 0)
                {
                    done.WaitOne(TimeSpan.FromSeconds(settings.StopAfterSeconds));
                }
                else
                {
                    done.WaitOne();
                }
                // Unhook while our console is still attached: stopping detaches it to
                // reach the child's console, and .NET's Ctrl+C hook cannot be removed
                // (it throws from a finalizer) once the console is gone.
                Console.CancelKeyPress -= onCancel;
                log.Info("stopping");
                supervisor.Stop(settings.StopTimeoutMs);
                log.Info("stopped");
            }
            return 0;
        }
    }
}

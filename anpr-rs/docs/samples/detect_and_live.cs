// ANPR API in C#: read one picture, or follow the running video of a camera. Uses only the .NET
// class library; the same file works on .NET 6 or newer and on .NET Framework 4.8 (there add
// references to System.Net.Http and System.Runtime.Serialization).
// Set ANPR_URL and ANPR_KEY, then:
//
//   detect_and_live me
//   detect_and_live detect car.jpg
//   detect_and_live live gate-1 folder-with-jpegs
using System;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using System.Text;
using System.Threading.Tasks;

// The members of the JSON answers that this program uses; all others are ignored.
[DataContract] public class Answer
{
    [DataMember] public bool ok;
    [DataMember] public Error error;
    [DataMember] public string role;
    [DataMember] public Company company;
    [DataMember] public long frame;
    [DataMember] public Result[] results;
    [DataMember] public Event[] events;
}
[DataContract] public class Error
{
    [DataMember] public string code;
    [DataMember] public string message;
}
[DataContract] public class Company
{
    [DataMember] public string id;
    [DataMember] public string name;
}
[DataContract] public class Result
{
    [DataMember] public string plate;
    [DataMember] public string status;
    [DataMember] public double? confidence;
    [DataMember] public double[] plate_box;      // x1, y1, x2, y2 in pixels of the sent picture
    [DataMember] public string vehicle;
    [DataMember] public string color;
    [DataMember] public double[] vehicle_box;
    [DataMember] public long? track_id;
}
[DataContract] public class Event
{
    [DataMember] public string id;
    [DataMember] public long seq;
    [DataMember] public string ts;
    [DataMember] public string camera_id;
    [DataMember] public string plate_text;
    [DataMember] public string plate_status;
    [DataMember] public string vehicle_type;
}
[DataContract] public class Picture
{
    [DataMember(EmitDefaultValue = false)] public string camera_id;
    [DataMember(EmitDefaultValue = false)] public long ts_ms;
    [DataMember(EmitDefaultValue = false)] public bool? detail;
    [DataMember] public string image_base64;
}

public class ApiException : Exception
{
    public readonly int Status;
    public readonly string Code;
    public readonly int RetryAfter;              // seconds, 0 = not given
    public ApiException(int status, Error error, int retryAfter)
        : base("HTTP " + status + " " + (error == null ? "no_json: not an answer of the API" : error.code + ": " + error.message))
    {
        Status = status;
        Code = error == null ? "no_json" : error.code;
        RetryAfter = retryAfter;
    }
}

public static class Api
{
    static readonly string Base = (Environment.GetEnvironmentVariable("ANPR_URL") ?? "http://127.0.0.1:8090").TrimEnd('/');
    static readonly HttpClient Http = NewClient();     // one for the whole program: keeps connections open

    static HttpClient NewClient()
    {
        // One connection for each camera; .NET Framework would open only two in all.
        var handler = new HttpClientHandler { MaxConnectionsPerServer = 256 };
        var client = new HttpClient(handler) { Timeout = TimeSpan.FromSeconds(30) };
        client.DefaultRequestHeaders.Add("X-API-Key", Environment.GetEnvironmentVariable("ANPR_KEY") ?? "");
        client.DefaultRequestHeaders.ExpectContinue = false;   // saves a round trip on .NET Framework
        return client;
    }

    /// One call; returns the JSON answer or throws ApiException.
    public static async Task<Answer> Call(HttpMethod method, string path, Picture body = null)
    {
        using (var request = new HttpRequestMessage(method, Base + path))
        {
            if (body != null)
                request.Content = new StringContent(ToJson(body), Encoding.UTF8, "application/json");
            using (var response = await Http.SendAsync(request))
            {
                var answer = FromJson(await response.Content.ReadAsByteArrayAsync());
                if (response.IsSuccessStatusCode && answer != null && answer.ok) return answer;
                var retry = response.Headers.RetryAfter;
                throw new ApiException((int)response.StatusCode, answer == null ? null : answer.error,
                    retry != null && retry.Delta.HasValue ? (int)retry.Delta.Value.TotalSeconds : 0);
            }
        }
    }

    static string ToJson(Picture body)
    {
        using (var stream = new MemoryStream())
        {
            new DataContractJsonSerializer(typeof(Picture)).WriteObject(stream, body);
            return Encoding.UTF8.GetString(stream.ToArray());
        }
    }

    static Answer FromJson(byte[] json)
    {
        try
        {
            using (var stream = new MemoryStream(json))
                return (Answer)new DataContractJsonSerializer(typeof(Answer)).ReadObject(stream);
        }
        catch (SerializationException)
        {
            return null;                         // not from the API, e.g. the error page of a proxy
        }
    }
}

/// Sends the pictures of one camera; store(event) is called once for every vehicle.
public class LiveCamera
{
    readonly string cameraId;
    readonly Action<Event> store;
    long? lastSeq;                               // highest "seq" you have stored for this camera
    bool missed;                                 // there may be events you have not got yet
    int failures;

    public LiveCamera(string cameraId, Action<Event> store, long? lastSeq = null)
    {
        this.cameraId = cameraId;
        this.store = store;
        this.lastSeq = lastSeq;
        missed = lastSeq != null;
    }

    /// Sends one picture. null = it failed; go on with the newest picture, not this one.
    public async Task<Answer> Send(byte[] jpeg, DateTimeOffset taken)
    {
        string reason;
        int wait = 0;
        try
        {
            if (lastSeq == null)                 // first start: only what happens from now on
            {
                var newest = await Api.Call(HttpMethod.Get, "/v1/events?camera_id=" + cameraId + "&limit=1");
                lastSeq = newest.events.Length > 0 ? newest.events[0].seq : 0;
            }
            var answer = await Api.Call(HttpMethod.Post, "/v1/live", new Picture
            {
                camera_id = cameraId,
                ts_ms = taken.ToUnixTimeMilliseconds(),
                image_base64 = Convert.ToBase64String(jpeg)
            });
            if (missed || answer.frame == 1) await CatchUp();   // 1: the camera or the server has started anew
            Keep(answer.events);
            missed = false;
            failures = 0;
            return answer;
        }
        catch (ApiException e)
        {
            if (e.Code == "invalid_image")       // this picture cannot be used, the next one can
            {
                Console.WriteLine("picture skipped: " + e.Message);
                return null;
            }
            if (e.Status != 429 && e.Status < 500) throw;   // wrong key, wrong request: waiting does not help
            reason = e.Message;
            wait = e.RetryAfter;
        }
        catch (HttpRequestException e) { reason = e.Message; }      // no connection, or it broke
        catch (IOException e) { reason = e.Message; }
        catch (TaskCanceledException) { reason = "no answer within 30 s"; }
        missed = true;
        failures++;
        if (wait <= 0) wait = Math.Min(1 << Math.Min(failures, 5), 30);
        Console.WriteLine("waiting " + wait + " s: " + reason);
        await Task.Delay(TimeSpan.FromSeconds(wait));
        return null;
    }

    void Keep(Event[] events)
    {
        foreach (var e in events.OrderBy(x => x.seq))
        {
            if (e.seq <= lastSeq) continue;      // stored already
            store(e);
            lastSeq = e.seq;
        }
    }

    /// Fetches the events of answers that never arrived.
    async Task CatchUp()
    {
        while (true)
        {
            var page = await Api.Call(HttpMethod.Get, "/v1/events?camera_id=" + cameraId + "&after=" + lastSeq);
            if (page.events.Length == 0) return;
            Keep(page.events);
        }
    }

    /// Ends the live camera now instead of 60 s after the last picture.
    public async Task Finish()
    {
        try { await Api.Call(HttpMethod.Delete, "/v1/live/" + cameraId); }
        catch (ApiException e) { if (e.Status != 404) throw; }   // 404: it has ended already
        await CatchUp();
    }
}

public static class Program
{
    const int Fps = 5;                           // pictures per second and camera: 4 to 10

    /// Here you write to your database; make e.id the unique key.
    static void Store(Event e)
    {
        Console.WriteLine("EVENT " + e.id + " " + e.ts + " " + e.camera_id + " " + e.plate_text + " " + e.plate_status + " " + e.vehicle_type);
    }

    static async Task Run(string[] args)
    {
        if (args.Length == 1 && args[0] == "me")
        {
            var me = await Api.Call(HttpMethod.Get, "/v1/me");
            Console.WriteLine(me.role + " " + (me.company == null ? "" : me.company.id + " " + me.company.name));
        }
        else if (args.Length == 2 && args[0] == "detect")
        {
            var picture = Convert.ToBase64String(File.ReadAllBytes(args[1]));
            var answer = await Api.Call(HttpMethod.Post, "/v1/detect", new Picture { image_base64 = picture, detail = false });
            foreach (var r in answer.results)
                Console.WriteLine(r.status + " " + r.plate + " " + r.confidence + " " + r.vehicle + " " + r.color
                    + " [" + string.Join(", ", r.plate_box ?? new double[0]) + "]");
        }
        else if (args.Length == 3 && args[0] == "live")
        {
            var camera = new LiveCamera(args[1], Store);
            foreach (var file in Directory.GetFiles(args[2], "*.jpg").OrderBy(x => x, StringComparer.Ordinal))
            {
                // With a real camera: take its newest picture here, never one from a queue.
                var taken = DateTimeOffset.UtcNow;
                var answer = await camera.Send(File.ReadAllBytes(file), taken);
                if (answer != null)              // draw these boxes over the picture
                    Console.WriteLine(answer.frame + " " + string.Join(", ", answer.results.Select(r => r.track_id + " " + r.plate + " " + r.status)));
                var rest = TimeSpan.FromSeconds(1.0 / Fps) - (DateTimeOffset.UtcNow - taken);
                if (rest > TimeSpan.Zero) await Task.Delay(rest);
            }
            await camera.Finish();
        }
        else
        {
            throw new ArgumentException("usage: detect_and_live me | detect <picture> | live <camera id> <folder>");
        }
    }

    public static int Main(string[] args)
    {
        try
        {
            Run(args).GetAwaiter().GetResult();
            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine("failed: " + e.Message);
            return 1;
        }
    }
}

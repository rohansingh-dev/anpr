// ANPR API in JavaScript (Node.js 18 or newer, no packages): read one picture, or follow the
// running video of a camera. Set ANPR_URL and ANPR_KEY, then:
//
//   node detect_and_live.js me
//   node detect_and_live.js detect car.jpg
//   node detect_and_live.js live gate-1 folder-with-jpegs
const { readFile, readdir } = require("node:fs/promises");
const { join } = require("node:path");

const BASE = (process.env.ANPR_URL ?? "http://127.0.0.1:8090").replace(/\/+$/, "");
const KEY = process.env.ANPR_KEY ?? "";
const FPS = 5; // pictures per second and camera: 4 to 10

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

class ApiError extends Error {
  constructor(status, code, message, retryAfter = 0) {
    super(status ? `HTTP ${status} ${code}: ${message}` : message);
    this.status = status; // 0 = no answer at all
    this.code = code;
    this.retryAfter = retryAfter; // seconds, 0 = not given
  }
}

// One call; returns the JSON answer or throws ApiError. fetch keeps the connection open.
async function call(method, path, body) {
  let res, text;
  try {
    res = await fetch(BASE + path, {
      method,
      headers: { "X-API-Key": KEY, ...(body && { "Content-Type": "application/json" }) },
      body: body && JSON.stringify(body),
      signal: AbortSignal.timeout(30_000),
    });
    text = await res.text(); // read it all, or the connection cannot be used again
  } catch (e) {
    throw new ApiError(0, "", `no connection: ${e.cause?.message ?? e.message}`);
  }
  let answer = {};
  try {
    answer = JSON.parse(text);
  } catch {
    // the error page of a proxy, for example
  }
  if (res.ok && answer.ok) return answer;
  const { code, message } = answer.error ?? { code: "no_json", message: "not an answer of the API" };
  throw new ApiError(res.status, code, message, Number(res.headers.get("retry-after")) || 0);
}

// Reads the plates in one picture.
async function detect(file) {
  const picture = (await readFile(file)).toString("base64");
  return (await call("POST", "/v1/detect", { image_base64: picture, detail: false })).results;
}

// Sends the pictures of one camera; store(event) is called once for every vehicle.
class LiveCamera {
  constructor(cameraId, store, lastSeq = null) {
    this.cameraId = cameraId;
    this.store = store;
    this.lastSeq = lastSeq; // highest "seq" you have stored for this camera
    this.missed = lastSeq !== null; // there may be events you have not got yet
    this.failures = 0;
  }

  // Sends one picture. null = it failed; go on with the newest picture, not this one.
  async send(jpeg, tsMs) {
    try {
      if (this.lastSeq === null) {
        // first start: only what happens from now on
        const { events } = await call("GET", `/v1/events?camera_id=${this.cameraId}&limit=1`);
        this.lastSeq = events.length ? events[0].seq : 0;
      }
      const answer = await call("POST", "/v1/live", {
        camera_id: this.cameraId, ts_ms: tsMs, image_base64: jpeg.toString("base64"),
      });
      if (this.missed || answer.frame === 1) await this.catchUp(); // 1: camera or server started anew
      await this.keep(answer.events);
      this.missed = false;
      this.failures = 0;
      return answer;
    } catch (e) {
      if (e.code === "invalid_image") {
        console.log("picture skipped:", e.message); // the next one can be fine
        return null;
      }
      const passing = e.status === 0 || e.status === 429 || e.status >= 500;
      if (!passing) throw e; // wrong key, wrong request: waiting does not help
      this.missed = true;
      this.failures += 1;
      const wait = e.retryAfter || Math.min(2 ** this.failures, 30);
      console.log(`waiting ${wait} s: ${e.message}`);
      await sleep(wait * 1000);
      return null;
    }
  }

  async keep(events) {
    for (const event of [...events].sort((a, b) => a.seq - b.seq)) {
      if (event.seq <= this.lastSeq) continue; // stored already
      await this.store(event);
      this.lastSeq = event.seq;
    }
  }

  // Fetches the events of answers that never arrived.
  async catchUp() {
    for (;;) {
      const { events } = await call("GET", `/v1/events?camera_id=${this.cameraId}&after=${this.lastSeq}`);
      if (!events.length) return;
      await this.keep(events);
    }
  }

  // Ends the live camera now instead of 60 s after the last picture.
  async finish() {
    try {
      await call("DELETE", `/v1/live/${this.cameraId}`);
    } catch (e) {
      if (e.status !== 404) throw e; // 404: it has ended already
    }
    await this.catchUp();
  }
}

// Here you write to your database; make event.id the unique key.
async function store(event) {
  console.log("EVENT", event.id, event.ts, event.camera_id, event.plate_text, event.plate_status, event.vehicle_type);
}

async function main([command, ...args]) {
  if (command === "me" && args.length === 0) {
    const me = await call("GET", "/v1/me");
    console.log(me.role, me.company, me.limits);
  } else if (command === "detect" && args.length === 1) {
    for (const r of await detect(args[0])) {
      console.log(r.status, r.plate, r.confidence, r.vehicle, r.color, r.plate_box);
    }
  } else if (command === "live" && args.length === 2) {
    const [cameraId, folder] = args;
    const camera = new LiveCamera(cameraId, store);
    const names = (await readdir(folder)).filter((n) => /\.jpe?g$/i.test(n)).sort();
    for (const name of names) {
      // With a real camera: take its newest picture here, never one from a queue.
      const started = Date.now();
      const answer = await camera.send(await readFile(join(folder, name)), started);
      if (answer) {
        // draw these boxes over the picture
        console.log(answer.frame, answer.results.map((r) => [r.track_id, r.plate, r.status].join(" ")));
      }
      await sleep(Math.max(0, 1000 / FPS - (Date.now() - started)));
    }
    await camera.finish();
  } else {
    throw new Error("usage: detect_and_live.js me | detect <picture> | live <camera id> <folder>");
  }
}

main(process.argv.slice(2)).catch((e) => {
  console.error("failed:", e.message);
  process.exitCode = 1;
});

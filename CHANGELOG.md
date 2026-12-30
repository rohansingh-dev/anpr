# Changes

## Next version (in work)

**Vehicle model trained for the night (31 Dec).** People on foot were often reported as `motorcycle` at night. The model now learned
them as a class of their own, which is left out of the exported file, so the API and its vehicle types are unchanged. On night
pictures kept out of training: people on foot taken for a vehicle 76 -> 14 of 91; auto-rickshaws right 32 -> 44 of 55 (measured at a
slightly lower limit); motorcycles found 422 -> 410 of 422, where a third of the missing ones are rickshaws or people that the old
model had marked wrongly. Plate exam: close plates unchanged; road plates found 89.1% -> 88.6%, right 80.1% -> 78.4%, wrong 0.7% as before.
Set: `training/build_veh13.py`; export with `--limit 0.46 --server-limit 0.40 --merge tractor=other --drop walker`.

**Plate reader trained on its own unsure plates (30 Dec, evening).** Plates marked "Not sure" were read by eye, corrected and used for
training. Exam, before -> now: close plates right 96.6% -> 97.1% (wrong 0), road plates right 78.2% -> 80.1% (wrong 0.7%, unchanged).
Recorded vehicles confirmed right: 52 -> 56 of 79, wrong 2 as before. Same speed.

**Plates that come into full view late.** A plate that was hidden or cut off at first used up its 8 readings and was not read
again when it was in full view (`AK3215` instead of `DL9CAK3215`). After the 8 quick readings it is now read every 0.45 s until
two readings agree. And a vehicle saved with an uncertain plate becomes confirmed when the same plate is read for certain within
`dedupe_window_ms`: the event keeps its id and its vehicle number (before, the certain reading was dropped as a repeat).

**One new vehicle type: `other`.** It appears in `vehicle_type` once the vehicle model that knows it is installed: tractors,
construction machines (JCB, bulldozer, road roller, forklift), carts, cycle rickshaws, quads, trams and trains. The seven
existing names are unchanged. Software that reads `vehicle_type` should accept the new word.

**New vehicle model** (`models/vehicle_dfine_s.onnx`, same seven types, does not give `other` yet), trained on 31,925
pictures. Before -> now: vehicles found in crowded pictures 85.1% -> 87.8%; a bare pole taken for a motorcycle in 13 -> 2 of
300 pictures. Exam: road plates right 77.3% -> 76.1% (wrong 0.7%, unchanged), close-ups right 97.8% -> 97.1% (wrong 0).
Same speed. The plate model is unchanged.

**Vehicle numbers go on after a restart.** The number of a vehicle and its plate (`extra.track_id`, `#11716` on the pictures) began
at 1 again after every restart. It now goes on per camera and is never used twice, also after old events are deleted or a backup is
restored. The dashboard shows it in the list, the details and the CSV file, and the saved picture carries it. The database moves
to version 4 at the first start: older programs cannot open it any more.

**More plates confirmed.** A plate is read up to 8 times, 0.15 s apart, until two readings agree (before: 4 times, 1 s apart, and
only on pictures as good as the best). On 79 night and day plates checked by eye 38 instead of 24 are confirmed, 1 wrong as
before. A known plate is read again now and then: if another plate is there, the second vehicle gets its own event. Numbers that
begin with five letters (`DLJSCQ0438`) are never confirmed. Settings: `max_ocr_per_track = 8`, `reread_interval_ms = 150`,
`verify_interval_ms = 500`; installations keep the values of their own file.

**Delhi numbers.** After `DL2` to `DL9` the plate reader now only accepts a letter, because Delhi has no districts above 18:
`DL95CK0289` is read as `DL9SCK0289`.

**No doubled cars after blurred guesses.** When the first pictures of a car gave wrong guesses (`GJ02CT6929`), its first right reading
(`UP82AT6929`) was taken for another vehicle: one car gave two entries, one of them "Not readable". A reading with the same last four
digits now stays with the car.

**Better plate reader.** `models/plate_ocr_lite.onnx` now holds two readers whose results are multiplied: the previous one and one
trained on 4,993 plates of our own cameras, day and night (`training/build_ocr_own.py`, `train_plate_ocr_lite.py --data`,
`training/join_ocr.py`). On 98 hard night plates that were never trained on, 73 instead of 60 are read right (accepted 58, 7 wrong;
before 50, 6 wrong). On 79 recorded vehicles 49 instead of 36 are confirmed right, 2 instead of 1 do not match. Settings and API are unchanged.
Since 30 December the two readers are the own-camera one and a larger one trained on the same data (limit 0.80): 52 of 79 vehicles right,
2 not matching; plate exam: close 96.6 % right and none wrong, road 78.2 % right and 0.7 % wrong (0.7 before).

**Raspberry Pi without AGPL models.** `vehicle_dfine_n_416.onnx` and `plate_dfine_n.onnx` (D-FINE, Apache-2.0) replace the two
Ultralytics models. Plate exam on a laptop CPU: road plates found 98.0 instead of 84.2 %, right 84.2 instead of 76.2 %, wrong 0.7 % both;
close plates right 96.6 instead of 95.7 %, none wrong. A picture takes 227 instead of 149 ms. Not tried on a real Pi yet.

**Best guess shown.** The dashboard, the live view and the saved pictures show the best guess when a number is not confirmed, marked
"Not sure" (a `?` in pictures). Alerts and webhooks still use confirmed numbers only. A vehicle is listed once its plate is confirmed or it has left the
picture. The API is unchanged: unconfirmed readings still have `plate_text`, with `extra.plate_status = "unconfirmed"`.

**New vehicle type `other`** (agreed with the customer): tractors, carts, construction machines and the like. In a test with 216
of them, 153 are now reported as `other`; before, 198 were not reported at all. Eight types in all.

**New colour model** (`models/vehicle_color.onnx`), trained on colours checked by eye, 745 of them from our own cameras. On 82
new daylight pictures: 65 right, 7 unknown, 10 wrong (before 27, 13, 42). White cars in the shade were called grey or black.

**Fixed: vehicles missing from the events**
- A camera that goes silent is connected again after 4 s instead of 10 s. Measured with a cut connection: pictures are back
  after 8.0 s, before 14.1 s. Vehicles that pass during the break are still missed.
- One camera's clock skips ahead by 0.95 s every second. Each skip was filled with copies: up to 47,964 pictures in one minute, and
  vehicles that stood still and then jumped. Such skips now count only as far as real time has passed (6 pictures per second again).
- One track could jump from a vehicle that was hidden or had left to the next one, so two vehicles gave one event. Now a box of
  another type must overlap the old place, and after a missed picture only a box close to the expected place continues a
  track. Same recordings, old and new rules: 154 -> 176 events in 3 busy minutes, 105 -> 112 in 100 calmer seconds.
- Every vehicle with a plate is saved. One without a plate is saved when it is clearly a vehicle (type at least 60% sure) and
  was fully in view or seen for a second (`no_plate_conf = 0.6`); the others are on the check list as `left_out`.
- Each vehicle is saved in the moment it is first seen, not when it has left the picture. Its event is updated when the plate is
  read better, and once more when the vehicle is finished; the same vehicle again is not saved twice. Webhooks, the live
  stream and polling with `after` still give each vehicle once, when it is finished.
- A plate read for two vehicles standing side by side no longer hides one of them; the second is saved without a plate.
- Pictures are saved about three times as fast (new JPEG encoder, same quality).
- The photo of a vehicle shows the whole vehicle whenever it was fully in view, then preferably with its plate. The plate
  picture still comes from the picture the plate was read best in. `extra.whole_vehicle` is `false` for a vehicle that was
  never fully in the camera's view. An event with a confirmed plate waits up to 3 s for a whole photo.
- A plate goes to the vehicle around it. Before, a plate up to 15% outside a vehicle was given to it, and in dense traffic that
  was the plate of a neighbour (about 1 in 20 plates on a busy camera).
- A vehicle number without an event of its own is on a check list with a picture and the reason (`data/unsaved/<day>/list.csv`, kept
  7 days): `repeat` = the vehicle saved as number `saved_as`, `no_vehicle` = a plate box without a vehicle.
- A vehicle without a readable plate was taken for the one seen just before it at the same place. It is now a new vehicle when
  the earlier one was driving on or when both were in one picture.

## 1.1.0 (2026-12-28)

The REST API, webhooks, event fields, vehicle type names and existing setting names are unchanged. One setting is new:
`[detect] person_keep_conf`. Some defaults changed (marked *).

**Models**
- Plate, vehicle and person detectors are now D-FINE (Apache-2.0); the Ultralytics models are gone from the server version.
- New colour model (`models/vehicle_color.onnx`, setting `[models] color`): 43 of 64 vehicles right on pictures kept for
  the test, 9 of 64 before. It says `unknown` when it is less than 40% sure.

**Fixed**
- Colour: black-and-white pictures (infrared at night) give no colour (`unknown`) instead of grey.
- A plate on a stopped or parked vehicle disappeared after a moment ("no motion" rule). It stays when it sits on a vehicle
  and the verifier is at least 90% sure.
- Motorcycles with a rider were removed as "only a person". Vehicles with a confidence of `person_keep_conf` (0.60) or
  more are kept.
- Vehicles close together were taken for one: `[detect] iou` 0.45 -> 0.60 *.
- One vehicle reported twice with a look-alike letter (Q/D, 8/B, 0/O ...): within 10 seconds and with the same vehicle type
  it is one event.
- Damaged video pictures (large areas in decoder grey) are skipped: not read, not saved.
- `intra_threads = 0` follows the CPU limit of a container (Linux).
- Close-ups: `[detect] big_vehicle_conf` 0.80 -> 0.55 *, matching the new vehicle model.

**New**
- Plates are read from three slightly different cut-outs, averaged.
- A number is accepted only when its weakest character is at least 65% sure: `[gate] min_char_prob` 0.50 -> 0.65 *.
  Fewer wrong numbers, and a few more plates without a number.
- Labels in the live picture carry the vehicle's number on the vehicle and its plate: `#12 CAR`, `#12 HR55BG2169`.
- NVIDIA version: `deploy/docker/Dockerfile.gpu` and `docker-compose.gpu.yml`, prepared for decoding video on the card.

**Not tested here:** Docker images, Linux and the RTX 5050. All tests ran on Windows with an RTX 4050.

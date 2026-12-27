# Evaluation set

A small part of our test set of 2026-12-23. The detectors and the OCR were not trained on these photos. Never train on
them, and never tune a setting with them.

| Folder | What |
|---|---|
| `close/` | 87 close photos, mostly gate cameras in Gujarat, each with one plate whose number is known |
| `road/` | 91 wide road-camera frames with real plates pasted over the plates of the vehicles; 98 numbers are known |
| `empty_road/` | 59 pieces of road without a vehicle: any plate here is a false one |
| `numbers.json` | the right numbers, read alike by two independent AI readers (not by people) |

## Run it

From the project folder, about 1.5 minutes on a laptop CPU. Needs Python 3, no packages. On Windows the program is `anpr.exe`:
write `--binary anpr-rs/target/release/anpr.exe`.

```bash
python training/eval_false_plates.py --binary anpr-rs/target/release/anpr --config anpr.toml --out evaluation/result.json --set close=evaluation/close/images --set road=evaluation/road/images --set empty=evaluation/empty_road --plate-gt close,road --numbers evaluation/numbers.json
```

## Our result (2026-12-27, CPU build, `anpr.team.toml`, Windows laptop)

| Set | Plate found | Right number | Wrong number | Time per picture |
|---|---|---|---|---|
| `close` (69 different numbers) | 97.1% | 95.7% | 0.0% | 0.29 s |
| `road` (51 different numbers) | 84.0% | 75.5% | 0.7% | 0.45 s |
| `empty_road` | no plate box in 59 pictures | | | 0.07 s |

These are the values under `numbers` in the output; each different number counts once. The rest got no number. The times were
taken while other work ran on the laptop.

## Read this before quoting the numbers

- **They are better than real use.** Only plates that could be read well enough to write down their number are counted.
  Over all 210 labelled plates in `road`, 77.1% were found and 46.2% got a number.
- On 357 cars it had never seen, the OCR alone gave 85% right and 2.5% wrong: 89% on infrared gate cameras like those it
  was trained on, 75% on other photos. Expect the lower value on new cameras. See `anpr-rs/docs/ACCURACY.md`.
- The set is small, so a difference of a few percent means little.
- These are single pictures. Live cameras also need two agreeing reads before a number is confirmed.

`road/` and `empty_road/` are derived from UVH-26 (AIM@IISc, Indian Institute of Science, CC BY 4.0,
https://huggingface.co/datasets/iisc-aim/UVH-26); re-encoded, cropped, and with plates pasted in. The pictures show real
number plates: keep them inside the team.

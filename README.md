<p align="center"><img src="docs/icon.svg" width="76" alt=""></p>

<h1 align="center">Reflexwright</h1>

<p align="center">Teach a small chip to understand its sensor.<br>Free, open source, one program. No cloud, no account.</p>

<p align="center"><a href="#get-it">Get it</a> · <a href="#how-it-works">How it works</a> · <a href="#what-is-not-proven-yet">What is not proven yet</a></p>

<p align="center">
<img src="docs/film.webp" width="860" alt="A quick tour. A model that only knows healthy motors turns from green to amber when a bearing wears out. Then the five steps: record a movement, train, look at the cloud of recordings, move the alarm line in the test, and compare the exported code with the app."><br>
<sub>The real program, sped up in places. The sensors in it are simulated.
<a href="docs/reflexwright.mp4">Watch it in full size</a> (21 seconds, no sound).</sub>
</p>

A microcontroller for a few euros can recognise a gesture, hear that a bearing wears out, or read the flow of a pump from its vibration. It only needs a model that fits into a few kilobytes. Reflexwright takes you from the first recording to the finished source code, on your own computer. Your data never leaves it.

## How it works

1. **Record.** Connect a board over USB, use the microphone, or open files that you already have. Give each recording a label.
2. **Train.** Press F5. You see the network work on live data while it learns.
3. **Look.** Every moment is a point in a cloud. Points in the wrong crowd are recordings worth a second look, and a click opens them.
4. **Test.** On recordings that were never used for anything else, with every mistake listed.
5. **Take it with you.** As an Arduino library, plain C, an ESP-IDF component or Rust. One click compiles the code, runs it, and compares every answer with the app, bit by bit.

No sensor at hand? Four simulated ones are built in.

## What a model can do

| | What it learns | Example |
| --- | --- | --- |
| **Tell apart** | which of your labels it is | wave, circle, shake |
| **Notice change** | only what is normal, so it also raises an alarm for faults that nobody recorded | a motor that starts to wear out |
| **Read a number** | a value from the signal | flow of a pump in l/min, from its vibration |

![A worn bearing raises an alarm, although the model only knows healthy motors](docs/motor-live.png)
<p align="center"><sub>This model has only ever seen healthy motors. The bearing starts to wear, and it speaks up.</sub></p>

| | |
| --- | --- |
| ![How far each recording is from normal](docs/motor-test.png) | ![What it said, and what is true](docs/pump-test.png) |
| The alarm is a line that you can drag. Faults lie to the right of it. | Reading the flow of a pump from its vibration. |
| ![The network at work on live data](docs/wrist-training.png) | ![All windows as a cloud](docs/wrist-map.png) |
| The network at work on live data. | All recordings as a cloud. What looks alike lies together. |

## What is in it

- **Data.** Record from a serial port, a microphone or the mouse, or read WAV, CSV, TSV, TXT, JSON and CBOR files and whole folders. Label parts of a recording, find loud moments automatically, and group recordings by person, day or machine, so that a group is never split between training and test.
- **Features.** Statistics and spectrum of movement, raw waveforms, spectrograms, mel bands and cepstrum, with optional filters. You see what they look like before you train.
- **Training.** Dense and convolutional networks, trained on the processor and rounded to 8 bits. You see the network work on live data.
- **Tuner.** Tries many settings, learns from each one what to try next, and keeps to the memory, flash and time that you allow.
- **Test.** Results per label and per group, the windows it got wrong, reaction times and false alarms, and a long stream that is put together from the test recordings.
- **Map.** All windows as a cloud in 3D. Those that look alike to the model lie together, and a click opens the recording.
- **Export.** C99, an Arduino library, an ESP-IDF component or a Rust `no_std` crate. No heap, no dependencies.
- **Proof.** One click compiles the exported code, runs it on your recordings and compares every answer with the app, bit by bit.
- **Boards.** Fourteen are built in, and you can describe your own.

## Get it

**Windows:** download [reflexwright-windows-x64.zip](https://github.com/diellirexhaj/reflexwright/releases/latest/download/reflexwright-windows-x64.zip), unpack it and start `reflexwright.exe`. Nothing gets installed. The file is not signed, so Windows may show "Windows protected your PC". Choose *More info*, then *Run anyway*.

**Or build it** with [Rust](https://rustup.rs) 1.95 or newer:

```
git clone https://github.com/diellirexhaj/reflexwright
cd reflexwright
cargo run --release
```

Then click one of the four examples on the first page and press **Train** (F5).

For the proof you also need a C compiler. The app looks for one by itself.

## Without the window

Everything the app does is a command. You can type it at the bottom of the window, or run it in a script:

```
cargo run --release --bin reflex -- "example motor; goal normal; train; verify; export arduino"
```

`reflex --help` lists all commands. It ends with 1 as soon as one of them fails, so it can also check a model in continuous integration.

## The same answer on the chip

Models often behave a little differently on a chip than on the computer, because logarithms, rounding and the order of sums differ. Here every step that the chip repeats is written in plain arithmetic in a fixed order, with its own logarithm and exponential. The exported C and Rust code follows the same steps and gives the same bits.

The tests check this for every kind of feature and every goal. They export the model, compile it with a real compiler and compare all answers, for single windows and for readings that arrive one by one.

## The test stays honest

Recordings that are set aside for the test are used for nothing else. They do not choose features, settings or the border of the alarm, and a test in this repository fails if they ever do.

There are two exceptions, and the app says so where they happen:

- If you want to notice change and set no fault aside, the test has to use the faults that also chose the features.
- *Take the best* for the confidence of a model that tells labels apart picks the value on the test itself.

## What is not proven yet

- **The examples are simulated.** On them, the wristband gets 98.5 % of the test windows right, the motor model notices 72 of 72 faults and raises a false alarm in 3 of 72 normal recordings, all from sessions made after its training, and the pump is off by 1.4 l/min on average between 0 and 40 l/min. Real sensors are harder.
- **A change between two normal states counts as unusual.** A motor that starts raises an alarm, unless you record some starts as normal too. And the fewer sessions you record, the more false alarms you get.
- **Without examples of faults, it notices fewer of them.** The app picks the features that show your faults best. If it has none to look at, it takes the steadiest ones, and in our trials it then missed between 6 % and 69 % of the unbalanced motors, while it still found every worn bearing.
- **Nothing has run on a real board yet.** The exported code is compiled and tested on a computer. The sketches are compiled against a small stand-in for the Arduino functions, not with the real Arduino or ESP-IDF tools.
- **Times for boards are estimates** from the kind of processor and its clock. Memory is counted, and the count is checked against the compiled code. The export contains a sketch that measures the real time on the board and compares its answers with the app.
- **A number stays inside the range it was trained on.** A pump model that saw 0 to 40 l/min will not say 50.
- **Only Windows 11 has been tried.** Linux and macOS should work, but nobody has checked.

## How it is built

| Crate | What is in it |
| --- | --- |
| `engine` | signals in, answers out: Fourier transform, features, networks, training, 8 bit arithmetic, outlines of normal |
| `studio` | recordings, imports, devices, builds, tuner, test, export and proof |
| `ui` | the window, drawn with [egui](https://github.com/emilk/egui) |
| `app` | the two programs, `reflexwright` and `reflex` |

```
cargo test
```

runs all tests, including those that compile the exported code.

## License

MIT. The fonts are Inter, under the SIL Open Font License, and Hack, which comes with egui. The licences of all packages inside the program are in [THIRD-PARTY.md](THIRD-PARTY.md).

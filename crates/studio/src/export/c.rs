//! C99 without a single dependency besides `sqrtf`, and without `malloc`.

use super::{File, comment, quoted, table};
use crate::model::Model;
use crate::recipe::Goal;
use reflexwright_engine::anomaly::triangle;
use reflexwright_engine::features::{Block, EMPHASIS, Extractor, MOVEMENT_FLOOR, Movement, Plan, REACH, Sound, Use};
use reflexwright_engine::quant::Kind8;
use std::fmt::Write;

pub(super) fn float(v: &f32) -> String {
    format!("{v:?}f")
}

fn whole<T: std::fmt::Display>(v: &T) -> String {
    v.to_string()
}

fn array<T>(out: &mut String, kind: &str, name: &str, values: &[T], write: impl Fn(&T) -> String) {
    let _ = writeln!(out, "static const {kind} {name}[{}] = {{\n{}\n}};\n", values.len(), table(values, write));
}

/// `reflex.h` and `reflex.c`.
pub fn files(model: &Model) -> Result<Vec<File>, String> {
    let e = Extractor::new(&model.block, model.input)?;
    Ok(vec![File::new("reflex.h", header(model)), File::new("reflex.c", source(model, &e))])
}

fn header(m: &Model) -> String {
    let seconds = m.input.len as f32 / m.input.rate;
    format!(
        r#"/* {name}
 *
 * Made with Reflexwright {version}. https://github.com/diellirexhaj/reflexwright
 * Do not edit, export it again instead. You may use this file in any project, without conditions.
 *
 * It looks at {seconds:.2} s of data at a time and answers every {every:.2} s:
 *
 *     reflex_answer answer;
 *     reflex_start();
 *     for (;;) {{
 *         float reading[REFLEX_AXES];          // {axes}
 *         read_sensor(reading);                // {rate} times per second
 *         {act}
 *     }}
 */
#ifndef REFLEX_H
#define REFLEX_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define REFLEX_RATE {ratef}
#define REFLEX_AXES {n_axes}
#define REFLEX_WINDOW {len}
#define REFLEX_STRIDE {stride}
#define REFLEX_CLASSES {classes}

/* What `heard` can be, besides the number of a class. */
#define REFLEX_UNSURE (-1)
#define REFLEX_UNUSUAL (-2)

{answer}
/* Forgets everything that was heard. Call it once at the start. */
void reflex_start(void);

/* Takes one reading of all axes. Returns 1 when there is a new answer. */
int reflex_push(const float *reading, reflex_answer *answer);

/* Answers for one whole window, REFLEX_WINDOW readings of REFLEX_AXES values, without smoothing.
 * It uses the same memory, so do not mix it with reflex_push. */
void reflex_window(const float *readings, reflex_answer *answer);

/* Name of a class, "unsure" or "unusual". */
const char *reflex_name(int heard);

#ifdef __cplusplus
}}
#endif
#endif
"#,
        name = comment(&m.name),
        version = env!("CARGO_PKG_VERSION"),
        every = m.stride as f32 / m.input.rate,
        axes = comment(&m.axes.join(", ")),
        rate = m.input.rate,
        ratef = float(&m.input.rate),
        n_axes = m.input.axes,
        len = m.input.len,
        stride = m.stride,
        classes = m.classes.len(),
        act = match m.goal() {
            Goal::Kinds => "if (reflex_push(reading, &answer) && answer.event)\n *             printf(\"%s\\n\", reflex_name(answer.heard));",
            Goal::Normal => "if (reflex_push(reading, &answer) && answer.event)\n *             printf(\"not normal: %f\\n\", answer.unusual);",
            Goal::Number => "if (reflex_push(reading, &answer) && answer.heard == 0)\n *             printf(\"%f\\n\", answer.value);",
        },
        answer = match &m.number {
            None if m.goal() == Goal::Kinds => KINDS.to_string(),
            None => NORMAL.to_string(),
            Some(n) => format!(
                "/* The answer is a number{}. It was trained on numbers from {} to {}. */\n#define REFLEX_NUMBER 1\n{NUMBER}",
                if n.unit.is_empty() { String::new() } else { format!(" in {}", comment(&n.unit)) },
                n.range[0],
                n.range[1]
            ),
        },
    )
}

const KINDS: &str = r#"typedef struct {
    float shares[REFLEX_CLASSES]; /* how sure it is of every class, adds up to 1 */
    float unusual;                /* above 1 is unlike the training data */
    int heard;                    /* after smoothing: a class, REFLEX_UNSURE or REFLEX_UNUSUAL */
    int event;                    /* 1 once, when something new starts */
} reflex_answer;
"#;

const NORMAL: &str = r#"/* This model knows only what is normal. */
#define REFLEX_NORMAL 1
typedef struct {
    float unusual; /* up to 1 is normal, 2 is twice as far away as nearly everything in training */
    int heard;     /* 0 for normal, REFLEX_UNSURE until it is clear, or REFLEX_UNUSUAL */
    int event;     /* 1 once, when it stops being normal */
} reflex_answer;
"#;

const NUMBER: &str = r#"typedef struct {
    float value;   /* the number, as the mean of the last REFLEX_AVERAGE answers */
    float raw;     /* the number from this window alone */
    float unusual; /* above 1 is unlike the training data, so do not trust the number */
    int heard;     /* 0 when the value is ready, REFLEX_UNSURE before that, or REFLEX_UNUSUAL */
    int event;     /* 1 once, when the signal becomes unusual */
} reflex_answer;
"#;

const LN: &str = r#"static float rx_ln(float x)
{
    static const float c[8] = {-0.1151461f, 0.11676999f, -0.12420141f, 0.14249323f,
                               -0.16668057f, 0.20000715f, -0.24999994f, 0.3333333f};
    uint32_t bits;
    int32_t e;
    float m, y, z, f;
    int i;
    memcpy(&bits, &x, 4);
    e = (int32_t)(bits >> 23) - 126;
    bits = (bits & 0x007fffffu) | 0x3f000000u;
    memcpy(&m, &bits, 4);
    if (m < 0.70710677f) {
        e -= 1;
        m = m + m - 1.0f;
    } else {
        m -= 1.0f;
    }
    f = (float)e;
    z = m * m;
    y = 0.070376836f;
    for (i = 0; i < 8; i++)
        y = y * m + c[i];
    y *= m;
    y *= z;
    y += f * -0.00021219444f;
    y -= 0.5f * z;
    return m + y + f * 0.6933594f;
}

"#;

const EXP: &str = r#"static float rx_exp(float x)
{
    static const float c[5] = {0.0013981999f, 0.008333452f, 0.041665796f, 0.16666666f, 0.5f};
    float f, y, z, p;
    int32_t n;
    uint32_t bits;
    int i;
    if (x < -87.0f)
        x = -87.0f;
    if (x > 88.0f)
        x = 88.0f;
    n = (int32_t)(1.442695f * x + (x >= 0.0f ? 0.5f : -0.5f));
    f = (float)n;
    x = x - f * 0.6933594f;
    x = x - f * -0.00021219444f;
    z = x * x;
    y = 0.00019875691f;
    for (i = 0; i < 5; i++)
        y = y * x + c[i];
    y = y * z + x + 1.0f;
    bits = (uint32_t)(n + 127) << 23;
    memcpy(&p, &bits, 4);
    return y * p;
}

"#;

const FFT: &str = r#"/* Fourier transform of RX_FFT real numbers, in place. */
static void rx_fft(float *x)
{
    const int half = RX_FFT / 2;
    int i, j = 0, size, start, k;
    for (i = 0; i < half; i++) {
        int bit = half >> 1;
        if (i < j) {
            float a = x[2 * i], b = x[2 * i + 1];
            x[2 * i] = x[2 * j];
            x[2 * i + 1] = x[2 * j + 1];
            x[2 * j] = a;
            x[2 * j + 1] = b;
        }
        while (bit > 0 && (j & bit)) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
    }
    for (size = 2; size <= half; size *= 2) {
        const int step = RX_FFT / size;
        for (start = 0; start < half; start += size) {
            for (k = 0; k < size / 2; k++) {
                const float c = rx_circle[2 * k * step], s = rx_circle[2 * k * step + 1];
                float *a = x + 2 * (start + k), *b = a + size;
                const float re = b[0] * c + b[1] * s;
                const float im = b[1] * c - b[0] * s;
                b[0] = a[0] - re;
                b[1] = a[1] - im;
                a[0] += re;
                a[1] += im;
            }
        }
    }
    {
        const float first = x[0] + x[1], last = x[0] - x[1];
        x[0] = first;
        x[1] = last;
    }
    for (k = 1; k <= half / 2; k++) {
        float *a = x + 2 * k, *b = x + 2 * (half - k);
        const float c = rx_circle[2 * k], s = rx_circle[2 * k + 1];
        const float e0 = 0.5f * (a[0] + b[0]), e1 = 0.5f * (a[1] - b[1]);
        const float o0 = 0.5f * (a[1] + b[1]), o1 = 0.5f * (b[0] - a[0]);
        const float re = o0 * c + o1 * s;
        const float im = o1 * c - o0 * s;
        a[0] = e0 + re;
        a[1] = e1 + im;
        b[0] = e0 - re;
        b[1] = im - e1;
    }
}

static float rx_power(const float *x, int k)
{
    if (k == 0)
        return x[0] * x[0];
    if (k == RX_FFT / 2)
        return x[1] * x[1];
    return x[2 * k] * x[2 * k] + x[2 * k + 1] * x[2 * k + 1];
}

"#;

fn source(m: &Model, e: &Extractor) -> String {
    let mut out = String::new();
    let o = &mut out;
    let _ = write!(
        o,
        r#"/* {name}: the model. See reflex.h for how to use it.
 *
 * The network runs in whole numbers, so every chip gets the same result. The features before it
 * use 32-bit floating point. To get the same last bits there as well, do not use -ffast-math.
 */
#include "reflex.h"

#include <math.h>
#include <string.h>

#if defined(__GNUC__) && !defined(__clang__) && defined(__OPTIMIZE__)
#pragma GCC optimize("fp-contract=off")
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#define RX_STEPS {steps}
#define RX_CHANNELS {channels}

"#,
        name = comment(&m.name),
        steps = e.steps,
        channels = e.channels,
    );
    let _ = writeln!(
        o,
        "static const char *const rx_names[REFLEX_CLASSES] = {{\n{}\n}};\n",
        table(&m.classes, |c| quoted(c))
    );
    let kinds = m.goal() == Goal::Kinds;
    if kinds {
        array(o, "uint8_t", "rx_quiet", &m.quiet, |q| (*q as u8).to_string());
    }
    array(o, "float", "rx_mean", &m.scaler.mean, float);
    array(o, "float", "rx_scale", &m.scaler.scale, float);
    if !matches!(e.plan, Plan::Waveform) && !matches!(&e.plan, Plan::Movement { fft: None, .. }) {
        o.push_str(LN);
    }
    if kinds {
        o.push_str(EXP);
    }
    features(o, m, e);
    if m.goal() != Goal::Normal {
        scaling(o, m);
        network(o, m);
    }
    answers(o, m);
    listening(o, m);
    streaming(o, m, e);
    out
}

fn fourier(o: &mut String, len: usize, circle: &[f32], hann: &[f32]) {
    let _ = writeln!(o, "#define RX_FFT {len}\n");
    array(o, "float", "rx_circle", circle, float);
    array(o, "float", "rx_hann", hann, float);
    o.push_str("static float rx_frame[RX_FFT];\n\n");
    o.push_str(FFT);
}

/// Everything from readings to features. Blocks that work step by step get `rx_step`, the others
/// `rx_features` for the whole window.
fn features(o: &mut String, m: &Model, e: &Extractor) {
    match (&e.block, &e.plan) {
        (Block::Movement(b), Plan::Movement { sections, fft, hann, bins, norm }) => {
            movement(o, b, m, sections, fft.as_ref().map(|f| (f.len(), &f.table[..], &hann[..])), *bins, *norm);
        }
        (_, Plan::Waveform) => o.push_str(
            r#"static void rx_features(const float *in, float *out)
{
    int step, a, i;
    for (step = 0; step < RX_STEPS; step++) {
        const int from = (int)((int32_t)step * REFLEX_WINDOW / RX_STEPS);
        const int to = (int)((int32_t)(step + 1) * REFLEX_WINDOW / RX_STEPS);
        for (a = 0; a < REFLEX_AXES; a++) {
            float sum = 0.0f;
            for (i = from; i < to; i++)
                sum += in[i * REFLEX_AXES + a];
            out[step * REFLEX_AXES + a] = sum / (float)(to - from);
        }
    }
}

"#,
        ),
        (_, Plan::Spectrogram { fft, hann, hop, norm }) => {
            fourier(o, fft.len(), &fft.table, hann);
            let _ = write!(
                o,
                r#"#define RX_FRAME RX_FFT
#define RX_HOP {hop}

static void rx_step(const float *in, float *out)
{{
    int a, i, k;
    for (a = 0; a < REFLEX_AXES; a++) {{
        float mean = 0.0f;
        for (i = 0; i < RX_FFT; i++)
            mean += in[i * REFLEX_AXES + a];
        mean /= (float)RX_FFT;
        for (i = 0; i < RX_FFT; i++)
            rx_frame[i] = (in[i * REFLEX_AXES + a] - mean) * rx_hann[i];
        rx_fft(rx_frame);
        for (k = 1; k <= RX_FFT / 2; k++)
            *out++ = rx_ln(rx_power(rx_frame, k) * {norm} + {floor});
    }}
}}

"#,
                norm = float(norm),
                floor = float(&MOVEMENT_FLOOR),
            );
        }
        (Block::Sound(s), Plan::Sound { fft, hann, frame, hop, bands, cosines, floor, norm }) => {
            fourier(o, fft.len(), &fft.table, hann);
            let spans: Vec<usize> = bands.spans.iter().flat_map(|&(a, b)| [a, b]).collect();
            array(o, "uint16_t", "rx_spans", &spans, whole);
            array(o, "float", "rx_weights", &bands.weights, float);
            let _ = writeln!(o, "#define RX_FRAME {frame}\n#define RX_HOP {hop}\n#define RX_BANDS {}\n", s.bands);
            if !cosines.is_empty() {
                array(o, "float", "rx_cosines", cosines, float);
            }
            sound(o, s, *floor, *norm);
        }
        _ => unreachable!("a plan always belongs to its block"),
    }
}

fn movement(
    o: &mut String,
    b: &Movement,
    m: &Model,
    sections: &[[f32; 5]],
    fft: Option<(usize, &[f32], &[f32])>,
    bins: (usize, usize),
    norm: f32,
) {
    if let Some((len, circle, hann)) = fft {
        fourier(o, len, circle, hann);
    }
    if b.uses.iter().any(|u| *u != Use::All) {
        // 0: nothing, 1: only the mean, 2: everything.
        let uses: Vec<u8> = (0..m.input.axes).map(|a| 2 - b.of(a) as u8).collect();
        array(o, "uint8_t", "rx_use", &uses, whole);
    }
    if !sections.is_empty() {
        array(o, "float", "rx_filter", sections.as_flattened(), float);
    }
    o.push_str(
        r#"static void rx_features(const float *in, float *out)
{
    static float work[REFLEX_WINDOW];
    int a, i;
    for (a = 0; a < REFLEX_AXES; a++) {
        float mean = 0.0f;
        /*off*/for (i = 0; i < REFLEX_WINDOW; i++) {
            work[i] = in[i * REFLEX_AXES + a];
            mean += work[i];
        }
        mean /= (float)REFLEX_WINDOW;
"#,
    );
    let mixed = b.uses.iter().any(|u| *u != Use::All);
    *o = o.replace("/*off*/", if mixed { "if (rx_use[a] == 0)\n            continue;\n        " } else { "" });
    if mixed {
        o.push_str("        if (rx_use[a] == 1) {\n            *out++ = mean;\n            continue;\n        }\n");
    }
    if b.tilt {
        o.push_str("        *out++ = mean;\n");
    }
    o.push_str("        for (i = 0; i < REFLEX_WINDOW; i++)\n            work[i] -= mean;\n");
    if !sections.is_empty() {
        let _ = write!(
            o,
            r#"        {{
            int s;
            for (s = 0; s < {n}; s++) {{
                const float *c = rx_filter + 5 * s;
                float s1 = 0.0f, s2 = 0.0f;
                for (i = 0; i < REFLEX_WINDOW; i++) {{
                    const float v = work[i];
                    const float y = c[0] * v + s1;
                    s1 = c[1] * v - c[3] * y + s2;
                    s2 = c[2] * v - c[4] * y;
                    work[i] = y;
                }}
            }}
        }}
"#,
            n = sections.len()
        );
    }
    if b.shape {
        let _ = write!(
            o,
            r#"        {{
            const float n = (float)REFLEX_WINDOW;
            float s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, power, rms;
            for (i = 0; i < REFLEX_WINDOW; i++) {{
                const float v = work[i], q = v * v;
                s2 += q;
                s3 += q * v;
                s4 += q * q;
            }}
            power = s2 / n;
            rms = sqrtf(power);
            *out++ = rms;
            *out++ = power > {floor} ? s3 / n / (power * rms) : 0.0f;
            *out++ = power > {floor} ? s4 / n / (power * power) - 3.0f : 0.0f;
        }}
"#,
            floor = float(&MOVEMENT_FLOOR)
        );
    }
    if b.extremes {
        o.push_str(
            r#"        {
            float low = work[0], high = work[0];
            for (i = 0; i < REFLEX_WINDOW; i++) {
                if (work[i] < low)
                    low = work[i];
                if (work[i] > high)
                    high = work[i];
            }
            *out++ = low;
            *out++ = high;
        }
"#,
        );
    }
    if b.crossings {
        o.push_str(
            r#"        {
            int count = 0;
            for (i = 1; i < REFLEX_WINDOW; i++)
                count += (work[i - 1] < 0.0f) != (work[i] < 0.0f);
            *out++ = (float)count / (float)(REFLEX_WINDOW - 1);
        }
"#,
        );
    }
    if let Some((len, ..)) = fft {
        let _ = write!(
            o,
            r#"        {{
            static float sums[RX_FFT / 2 + 1];
            int f, k;
            memset(sums, 0, sizeof sums);
            for (f = 0; f < {frames}; f++) {{
                for (i = 0; i < RX_FFT; i++) {{
                    const int from = f * (RX_FFT / 2) + i;
                    rx_frame[i] = from < REFLEX_WINDOW ? work[from] * rx_hann[i] : 0.0f;
                }}
                rx_fft(rx_frame);
                for (k = 1; k <= RX_FFT / 2; k++) {{
{gather}                }}
            }}
            for (k = {first}; k < {last}; k++)
                *out++ = rx_ln(sums[k] * {norm} + {floor});
        }}
"#,
            gather = if b.peak {
                "                    const float power = rx_power(rx_frame, k);\n                    if (power > sums[k])\n                        sums[k] = power;\n"
            } else {
                "                    sums[k] += rx_power(rx_frame, k);\n"
            },
            frames = Extractor::movement_frames(m.input.len, len),
            first = bins.0,
            last = bins.1,
            norm = float(&norm),
            floor = float(&MOVEMENT_FLOOR),
        );
    }
    if b.quarters {
        o.push_str(
            r#"        {
            int gap, at;
            for (gap = REFLEX_WINDOW / 2; gap > 0; gap /= 2) {
                for (i = gap; i < REFLEX_WINDOW; i++) {
                    const float v = work[i];
                    for (at = i; at >= gap && work[at - gap] > v; at -= gap)
                        work[at] = work[at - gap];
                    work[at] = v;
                }
            }
            for (i = 1; i < 4; i++)
                *out++ = work[(int32_t)(REFLEX_WINDOW - 1) * i / 4];
        }
"#,
        );
    }
    o.push_str("    }\n}\n\n");
}

fn sound(o: &mut String, s: &Sound, floor: f32, norm: f32) {
    let _ = write!(
        o,
        r#"static void rx_step(const float *in, float *out)
{{
    const float *w = rx_weights;
    int i, b;
{bands}    memset(rx_frame, 0, sizeof rx_frame);
    rx_frame[0] = in[0] * {rest} * rx_hann[0];
    for (i = 1; i < RX_FRAME; i++)
        rx_frame[i] = (in[i] - {emphasis} * in[i - 1]) * rx_hann[i];
    rx_fft(rx_frame);
    for (b = 0; b < RX_BANDS; b++) {{
        const int first = rx_spans[2 * b], count = rx_spans[2 * b + 1];
        float sum = 0.0f;
        for (i = 0; i < count; i++)
            sum += rx_power(rx_frame, first + i) * w[i];
        w += count;
        {target}[b] = rx_ln(sum * {norm} + {floor});
    }}
"#,
        bands = if s.coefficients > 0 { "    float bands[RX_BANDS];\n" } else { "" },
        target = if s.coefficients > 0 { "bands" } else { "out" },
        rest = float(&(1.0 - EMPHASIS)),
        emphasis = float(&EMPHASIS),
        norm = float(&norm),
        floor = float(&floor),
    );
    if s.coefficients > 0 {
        o.push_str(
            r#"    for (i = 0; i < RX_CHANNELS; i++) {
        float sum = 0.0f;
        for (b = 0; b < RX_BANDS; b++)
            sum += rx_cosines[i * RX_BANDS + b] * bands[b];
        out[i] = sum;
    }
"#,
        );
    }
    o.push_str("}\n\n");
}

const LAYERS: &str = r#"typedef struct {
    const int8_t *w;
    const int32_t *b, *m;
    const uint8_t *s;
    int from, to, floor;
} rx_layer;

static int8_t rx_finish(int32_t sum, const rx_layer *l, int c)
{
    const int64_t v = (int64_t)sum * l->m[c] + ((int64_t)1 << (l->s[c] - 1));
    int32_t y = (int32_t)(v >> l->s[c]) + l->to;
    if (y < l->floor)
        y = l->floor;
    if (y > 127)
        y = 127;
    return (int8_t)y;
}

"#;

const DENSE: &str = r#"static void rx_dense(const int8_t *x, int8_t *y, const rx_layer *l, int in, int units)
{
    const int8_t *w = l->w;
    int u, i;
    for (u = 0; u < units; u++) {
        int32_t sum = l->b[u];
        for (i = 0; i < in; i++)
            sum += (int32_t)*w++ * (x[i] - l->from);
        y[u] = rx_finish(sum, l, u);
    }
}

"#;

const OVERLAP: &str = r#"/* The part of a filter that lies inside the signal at step t. */
static int rx_overlap(int t, int steps, int kernel, int *from, int *skip)
{
    const int before = (kernel - 1) / 2;
    const int to = t + kernel - before < steps ? t + kernel - before : steps;
    *from = t > before ? t - before : 0;
    *skip = t < before ? before - t : 0;
    return to - *from;
}

"#;

const CONV: &str = r#"static void rx_conv(const int8_t *x, int8_t *y, const rx_layer *l, int steps, int channels, int filters, int kernel)
{
    int t, f, i;
    for (t = 0; t < steps; t++) {
        int from, skip;
        const int n = rx_overlap(t, steps, kernel, &from, &skip) * channels;
        const int8_t *part = x + from * channels;
        for (f = 0; f < filters; f++) {
            const int8_t *w = l->w + (f * kernel + skip) * channels;
            int32_t sum = l->b[f];
            for (i = 0; i < n; i++)
                sum += (int32_t)w[i] * (part[i] - l->from);
            *y++ = rx_finish(sum, l, f);
        }
    }
}

"#;

const DEPTHWISE: &str = r#"static void rx_depthwise(const int8_t *x, int8_t *y, const rx_layer *l, int steps, int channels, int kernel)
{
    int t, c, k;
    for (t = 0; t < steps; t++) {
        int from, skip;
        const int n = rx_overlap(t, steps, kernel, &from, &skip);
        for (c = 0; c < channels; c++) {
            int32_t sum = l->b[c];
            for (k = 0; k < n; k++)
                sum += (int32_t)l->w[(skip + k) * channels + c] * (x[(from + k) * channels + c] - l->from);
            *y++ = rx_finish(sum, l, c);
        }
    }
}

"#;

const POOL: &str = r#"static void rx_pool(const int8_t *x, int8_t *y, int steps, int channels, int size)
{
    int t, c, k;
    for (t = 0; t < steps; t++) {
        for (c = 0; c < channels; c++) {
            int8_t best = x[c];
            for (k = 1; k < size; k++)
                if (x[k * channels + c] > best)
                    best = x[k * channels + c];
            *y++ = best;
        }
        x += size * channels;
    }
}

"#;

const AVERAGE: &str = r#"static void rx_average(const int8_t *x, int8_t *y, int steps, int channels)
{
    int t, c;
    for (c = 0; c < channels; c++) {
        int32_t sum = 0;
        for (t = 0; t < steps; t++)
            sum += x[t * channels + c] + 128;
        y[c] = (int8_t)((2 * sum + steps) / (2 * steps) - 128);
    }
}

"#;

fn network(o: &mut String, m: &Model) {
    let net = &m.net;
    let _ = writeln!(
        o,
        "/* The network: {} bytes of constants, {} bytes of memory, {} multiplications. */\n#define RX_ARENA {}\n",
        net.size(),
        net.memory(),
        net.work(),
        net.memory()
    );
    let uses = |f: fn(&Kind8) -> bool| net.layers.iter().any(|l| f(&l.kind));
    o.push_str(LAYERS);
    o.push_str(DENSE);
    let conv = uses(|k| matches!(k, Kind8::Conv { .. }));
    let depthwise = uses(|k| matches!(k, Kind8::Depthwise { .. }));
    for (used, code) in [
        (conv || depthwise, OVERLAP),
        (conv, CONV),
        (depthwise, DEPTHWISE),
        (uses(|k| matches!(k, Kind8::Pool { .. })), POOL),
        (uses(|k| matches!(k, Kind8::Average)), AVERAGE),
    ] {
        if used {
            o.push_str(code);
        }
    }
    for (i, l) in net.layers.iter().enumerate().filter(|(_, l)| !l.weights.is_empty()) {
        array(o, "int8_t", &format!("rx_w{i}"), &l.weights, whole);
        array(o, "int32_t", &format!("rx_b{i}"), &l.bias, whole);
        array(o, "int32_t", &format!("rx_m{i}"), &l.multiplier, whole);
        array(o, "uint8_t", &format!("rx_s{i}"), &l.shift, whole);
        let _ = writeln!(
            o,
            "static const rx_layer rx_l{i} = {{rx_w{i}, rx_b{i}, rx_m{i}, rx_s{i}, {}, {}, {}}};\n",
            l.from.zero, l.to.zero, l.floor
        );
    }
    let kinds = m.goal() == Goal::Kinds;
    let _ = write!(
        o,
        r#"/* From features to {what}. */
static void rx_network(const float *f, float loudness, float *{out})
{{
    static int8_t arena[RX_ARENA];
    {own}int32_t q;
    int t, c;
    for (t = 0; t < RX_STEPS; t++)
        for (c = 0; c < RX_CHANNELS; c++) {{
            const float v = rx_feature(f, t, c, loudness) / {scale};
            q = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f) + ({zero});
            arena[t * RX_CHANNELS + c] = (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
        }}
"#,
        what = if kinds { "the share of every class" } else { "the number" },
        out = if kinds { "shares" } else { "raw" },
        own = if kinds { "float top, sum = 0.0f;\n    int i;\n    " } else { "" },
        scale = float(&net.input.scale),
        zero = net.input.zero,
    );
    // Every layer reads at one end of the memory and writes at the other.
    let mut from = 0;
    for (i, l) in net.layers.iter().enumerate() {
        let to = if from == 0 { net.memory() - l.outputs() } else { 0 };
        let (steps, channels) = l.input;
        let _ = match l.kind {
            Kind8::Dense => writeln!(o, "    rx_dense(arena + {from}, arena + {to}, &rx_l{i}, {}, {});", l.inputs(), l.outputs()),
            Kind8::Conv { kernel } => writeln!(o, "    rx_conv(arena + {from}, arena + {to}, &rx_l{i}, {steps}, {channels}, {}, {kernel});", l.output.1),
            Kind8::Depthwise { kernel } => writeln!(o, "    rx_depthwise(arena + {from}, arena + {to}, &rx_l{i}, {steps}, {channels}, {kernel});"),
            Kind8::Pool { size } => writeln!(o, "    rx_pool(arena + {from}, arena + {to}, {}, {channels}, {size});", l.output.0),
            Kind8::Average => writeln!(o, "    rx_average(arena + {from}, arena + {to}, {steps}, {channels});"),
        };
        from = to;
    }
    if let Some(n) = &m.number {
        let _ = write!(
            o,
            "    *raw = (float)(arena[{from}] - ({zero})) * {scale} * {spread} + {middle};\n}}\n\n",
            zero = net.output.zero,
            scale = float(&net.output.scale),
            spread = float(&n.spread),
            middle = float(&n.middle),
        );
        return;
    }
    let _ = write!(
        o,
        r#"    for (i = 0; i < REFLEX_CLASSES; i++)
        shares[i] = (float)(arena[{from} + i] - ({zero})) * {scale};
    top = shares[0];
    for (i = 1; i < REFLEX_CLASSES; i++)
        if (shares[i] > top)
            top = shares[i];
    for (i = 0; i < REFLEX_CLASSES; i++) {{
        shares[i] = rx_exp(shares[i] - top);
        sum += shares[i];
    }}
    for (i = 0; i < REFLEX_CLASSES; i++)
        shares[i] /= sum;
}}

"#,
        zero = net.output.zero,
        scale = float(&net.output.scale),
    );
}

fn answers(o: &mut String, m: &Model) {
    if let Some(a) = &m.anomaly {
        array(o, "float", "rx_centres", &a.centres, float);
        array(o, "float", "rx_reach", &a.reach, float);
        if !a.shapes.is_empty() {
            array(o, "float", "rx_shapes", &a.shapes, float);
        }
        if !a.used.is_empty() {
            array(o, "uint16_t", "rx_watched", &a.used, whole);
        }
        let _ = write!(
            o,
            r#"/* How far the features are from everything in training. */
static float rx_unusual(const float *f, float loudness)
{{
    static float mean[{width}];
    float best = 3.4028235e38f;
{first}    int k, t, g;
    for (k = 0; k < {width}; k++) {{
        const int c = {channel};
        float sum = 0.0f;
        for (t = 0; t < RX_STEPS; t++)
            sum += {value};
        mean[k] = (sum / (float)RX_STEPS - rx_mean[c]) * rx_scale[c];
    }}
    for (g = 0; g < {groups}; g++) {{
        float sum = 0.0f, score;
{group}        score = sqrtf(sum) * rx_reach[g];
        if (score < best)
            best = score;
    }}
    return best;
}}

"#,
            groups = a.reach.len(),
            width = a.width(),
            first = match loud(m) {
                None => "    (void)loudness;\n",
                _ => "",
            },
            channel = if a.used.is_empty() { "k" } else { "rx_watched[k]" },
            value = match loud(m) {
                None => "f[t * RX_CHANNELS + c]",
                Some("1") => "c == 0 ? f[t * RX_CHANNELS + c] - loudness : f[t * RX_CHANNELS + c]",
                Some(_) => "f[t * RX_CHANNELS + c] - loudness",
            },
            group = if a.shapes.is_empty() {
                format!(
                    "        for (k = 0; k < {w}; k++) {{\n            const float d = mean[k] - rx_centres[g * {w} + k];\n            sum += d * d;\n        }}\n",
                    w = a.width()
                )
            } else {
                format!(
                    r#"        /* A triangle of weights makes every group round before the distance is taken. */
        const float *w = rx_shapes + g * {triangle};
        for (k = 0; k < {w}; k++) {{
            float s = 0.0f;
            for (t = 0; t <= k; t++)
                s += *w++ * (mean[t] - rx_centres[g * {w} + t]);
            sum += s * s;
        }}
"#,
                    w = a.width(),
                    triangle = triangle(a.width())
                )
            },
        );
    }
    o.push_str("static void rx_answer(const float *f, reflex_answer *answer)\n{\n    float loudness = 0.0f;\n");
    if let Some(used) = loud(m) {
        let _ = write!(
            o,
            r#"    int t, c;
    for (t = 0; t < RX_STEPS; t++)
        for (c = 0; c < {used}; c++)
            loudness += f[t * RX_CHANNELS + c];
    loudness = loudness / (float)(RX_STEPS * {used});
"#
        );
    }
    let _ = write!(
        o,
        r#"{network}    answer->unusual = {unusual};
    answer->heard = REFLEX_UNSURE;
    answer->event = 0;
}}

"#,
        network = match m.goal() {
            Goal::Kinds => "    rx_network(f, loudness, answer->shares);\n",
            Goal::Number => "    rx_network(f, loudness, &answer->raw);\n",
            Goal::Normal => "",
        },
        unusual = if m.anomaly.is_some() { "rx_unusual(f, loudness)" } else { "0.0f" },
    );
}

/// How many channels carry the loudness, if it is taken out.
fn loud(m: &Model) -> Option<&'static str> {
    match m.block {
        Block::Sound(Sound { any_loudness: true, coefficients, .. }) => {
            Some(if coefficients > 0 { "1" } else { "RX_CHANNELS" })
        }
        _ => None,
    }
}

/// One feature at a time, brought to the size the network knows.
fn scaling(o: &mut String, m: &Model) {
    let _ = write!(
        o,
        r#"static float rx_feature(const float *f, int t, int c, float loudness)
{{
    float v = f[t * RX_CHANNELS + c];
{loudness}    v = (v - rx_mean[c]) * rx_scale[c];
    return v < -{reach} ? -{reach} : v > {reach} ? {reach} : v;
}}

"#,
        loudness = match loud(m) {
            Some("1") => "    if (c == 0)\n        v -= loudness;\n",
            Some(_) => "    v -= loudness;\n",
            None => "    (void)loudness;\n",
        },
        reach = float(&REACH),
    );
}

/// Smoothing for models whose only event is that something is unusual.
fn watching(o: &mut String, m: &Model) {
    let number = m.goal() == Goal::Number;
    let _ = write!(
        o,
        r#"/* Smoothing. Change these to taste. */
#ifndef REFLEX_AVERAGE
#define REFLEX_AVERAGE {average} /* answers in a row that count together */
#endif
#ifndef REFLEX_REST
#define REFLEX_REST {rest} /* answers without a new alarm after one */
#endif
#ifndef REFLEX_UNUSUAL_ABOVE
#define REFLEX_UNUSUAL_ABOVE {unusual} /* 0 switches it off */
#endif

{history}static int rx_filled, rx_resting, rx_last, rx_odd;

static void rx_listen(reflex_answer *a)
{{
    const int odd = REFLEX_UNUSUAL_ABOVE > 0.0f && a->unusual > REFLEX_UNUSUAL_ABOVE;
{take}    if (rx_filled < REFLEX_AVERAGE)
        rx_filled++;
{mean}    rx_odd = !odd ? 0 : rx_odd < REFLEX_AVERAGE ? rx_odd + 1 : rx_odd;
    if (rx_odd == REFLEX_AVERAGE)
        a->heard = REFLEX_UNUSUAL;
    else if (!odd && rx_filled == REFLEX_AVERAGE)
        a->heard = 0;
    else
        a->heard = REFLEX_UNSURE;
    if (rx_resting > 0)
        rx_resting--;
    a->event = a->heard == REFLEX_UNUSUAL && a->heard != rx_last && rx_resting == 0;
    if (a->event)
        rx_resting = REFLEX_REST;
    if (a->event || a->heard == 0 || (a->heard == REFLEX_UNSURE && rx_resting == 0))
        rx_last = a->heard;
}}

const char *reflex_name(int heard)
{{
    return heard == 0 ? rx_names[0] : heard == REFLEX_UNUSUAL ? "unusual" : "unsure";
}}

"#,
        average = m.listening.average.max(1),
        rest = m.listening.rest,
        unusual = float(&if m.anomaly.is_some() { m.listening.unusual } else { 0.0 }),
        history = if number { "static float rx_history[REFLEX_AVERAGE];\nstatic int rx_at;\n" } else { "" },
        take = if number {
            "    float sum = 0.0f;\n    int k;\n    rx_history[rx_at] = a->raw;\n    rx_at = (rx_at + 1) % REFLEX_AVERAGE;\n"
        } else {
            ""
        },
        mean = if number { "    for (k = 0; k < rx_filled; k++)\n        sum += rx_history[k];\n    a->value = sum / (float)rx_filled;\n" } else { "" },
    );
}

fn listening(o: &mut String, m: &Model) {
    if m.goal() != Goal::Kinds {
        return watching(o, m);
    }
    let l = &m.listening;
    let _ = write!(
        o,
        r#"/* Smoothing: turn many answers into one event. Change these to taste. */
#ifndef REFLEX_AVERAGE
#define REFLEX_AVERAGE {average}
#endif
#ifndef REFLEX_THRESHOLD
#define REFLEX_THRESHOLD {threshold}
#endif
#ifndef REFLEX_REST
#define REFLEX_REST {rest}
#endif
#ifndef REFLEX_UNUSUAL_ABOVE
#define REFLEX_UNUSUAL_ABOVE {unusual} /* 0 switches it off */
#endif

static float rx_history[REFLEX_AVERAGE][REFLEX_CLASSES];
static int rx_filled, rx_at, rx_resting, rx_last, rx_odd;

static void rx_listen(reflex_answer *a)
{{
    const int odd = REFLEX_UNUSUAL_ABOVE > 0.0f && a->unusual > REFLEX_UNUSUAL_ABOVE;
    float best_mean = 0.0f;
    int c, k, best = 0, counts;
    for (c = 0; c < REFLEX_CLASSES; c++)
        rx_history[rx_at][c] = a->shares[c];
    rx_at = (rx_at + 1) % REFLEX_AVERAGE;
    if (rx_filled < REFLEX_AVERAGE)
        rx_filled++;
    for (c = 0; c < REFLEX_CLASSES; c++) {{
        float sum = 0.0f;
        for (k = 0; k < rx_filled; k++)
            sum += rx_history[k][c];
        sum /= (float)rx_filled;
        if (c == 0 || sum > best_mean) {{
            best = c;
            best_mean = sum;
        }}
    }}
    rx_odd = !odd ? 0 : rx_odd < REFLEX_AVERAGE ? rx_odd + 1 : rx_odd;
    if (rx_odd == REFLEX_AVERAGE)
        a->heard = REFLEX_UNUSUAL;
    else if (!odd && rx_filled == REFLEX_AVERAGE && best_mean >= REFLEX_THRESHOLD)
        a->heard = best;
    else
        a->heard = REFLEX_UNSURE;
    if (rx_resting > 0)
        rx_resting--;
    counts = a->heard == REFLEX_UNUSUAL || (a->heard >= 0 && !rx_quiet[a->heard]);
    a->event = counts && a->heard != rx_last && rx_resting == 0;
    if (a->event)
        rx_resting = REFLEX_REST;
    if (a->event || (a->heard >= 0 && rx_quiet[a->heard]) || (a->heard == REFLEX_UNSURE && rx_resting == 0))
        rx_last = a->heard;
}}

const char *reflex_name(int heard)
{{
    if (heard >= 0 && heard < REFLEX_CLASSES)
        return rx_names[heard];
    return heard == REFLEX_UNUSUAL ? "unusual" : "unsure";
}}

"#,
        average = l.average.max(1),
        threshold = float(&l.threshold),
        rest = l.rest,
        unusual = float(&if m.anomaly.is_some() { l.unusual } else { 0.0 }),
    );
}

fn streaming(o: &mut String, m: &Model, e: &Extractor) {
    let reset = match m.goal() {
        Goal::Normal => "    rx_filled = rx_resting = rx_odd = rx_have = 0;\n    rx_last = REFLEX_UNSURE;\n",
        _ => "    rx_filled = rx_at = rx_resting = rx_odd = rx_have = 0;\n    rx_last = REFLEX_UNSURE;\n",
    };
    if matches!(e.plan, Plan::Movement { .. } | Plan::Waveform) {
        let _ = write!(
            o,
            r#"static float rx_readings[REFLEX_WINDOW * REFLEX_AXES];
static int rx_have;

void reflex_start(void)
{{
{reset}}}

void reflex_window(const float *readings, reflex_answer *answer)
{{
    static float f[RX_STEPS * RX_CHANNELS];
    rx_features(readings, f);
    rx_answer(f, answer);
}}

int reflex_push(const float *reading, reflex_answer *answer)
{{
    memcpy(rx_readings + rx_have * REFLEX_AXES, reading, REFLEX_AXES * sizeof(float));
    if (++rx_have < REFLEX_WINDOW)
        return 0;
    reflex_window(rx_readings, answer);
    rx_listen(answer);
    rx_have -= REFLEX_STRIDE;
    memmove(rx_readings, rx_readings + REFLEX_STRIDE * REFLEX_AXES, sizeof(float) * REFLEX_AXES * (size_t)rx_have);
    return 1;
}}
"#
        );
        return;
    }
    let hop = match &e.plan {
        Plan::Spectrogram { hop, .. } | Plan::Sound { hop, .. } => *hop,
        _ => 1,
    };
    let _ = write!(
        o,
        r#"/* Only one frame of readings is kept. What is remembered of the past are its features. */
static float rx_readings[RX_FRAME * REFLEX_AXES];
static float rx_rows[RX_STEPS * RX_CHANNELS];
static int rx_have, rx_steps, rx_wait;

void reflex_start(void)
{{
{reset}    rx_steps = rx_wait = 0;
}}

void reflex_window(const float *readings, reflex_answer *answer)
{{
    int t;
    for (t = 0; t < RX_STEPS; t++)
        rx_step(readings + t * RX_HOP * REFLEX_AXES, rx_rows + t * RX_CHANNELS);
    rx_answer(rx_rows, answer);
    rx_steps = rx_have = rx_wait = 0;
}}

int reflex_push(const float *reading, reflex_answer *answer)
{{
    memcpy(rx_readings + rx_have * REFLEX_AXES, reading, REFLEX_AXES * sizeof(float));
    if (++rx_have < RX_FRAME)
        return 0;
    if (rx_steps == RX_STEPS) {{
        memmove(rx_rows, rx_rows + RX_CHANNELS, sizeof(float) * RX_CHANNELS * (RX_STEPS - 1));
        rx_steps--;
    }}
    rx_step(rx_readings, rx_rows + rx_steps * RX_CHANNELS);
    rx_steps++;
    rx_have = RX_FRAME - RX_HOP;
    memmove(rx_readings, rx_readings + RX_HOP * REFLEX_AXES, sizeof(float) * REFLEX_AXES * (size_t)rx_have);
    if (rx_wait > 0)
        rx_wait--;
    if (rx_steps < RX_STEPS || rx_wait > 0)
        return 0;
    rx_wait = {wait};
    rx_answer(rx_rows, answer);
    rx_listen(answer);
    return 1;
}}
"#,
        wait = m.stride / hop,
    );
}

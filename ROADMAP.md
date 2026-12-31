# FlashTile roadmap: models

This page lists the open models I plan to write FlashTile kernels for, and the order I'd do them in.
All of them are widely used, and all but one are under 50B parameters, counting every weight. The
exception is Qwen4-35B-A3B. Its name counts 35B, but it's 57B with its n-gram embeddings and its
built-in drafting layer. I'm including it because so many people run it. The README's "Coming soon"
section covers the kernels themselves.

Everything here is planned, not done. The models marked "3-month plan" are the ones I'm asking for a
grant to cover. The rest come after that, and I'm not promising dates for them.

## The models

| Order | Model | Size | License | Status |
|---|---|---|---|---|
| 1 | Qwen3.8-27B | 27.8B | Apache 2.0 | Planned, 3-month plan |
| 2 | Qwen3.6-27B | 27.8B | Apache 2.0 | Planned, 3-month plan |
| 3 | Gemma 4 31B | 31.3B | Apache 2.0 | Planned, 3-month plan |
| 4 | Inkling 2 Mini | 26.4B | Apache 2.0 | Planned, 3-month plan (profile only) |
| 5 | Qwen3.6-35B-A3B | 36.0B | Apache 2.0 | Planned |
| 6 | Ornith 1.5 35B-A3B | 36.0B | MIT | Planned |
| 7 | Qwen4-35B-A3B | 56.8B | Apache 2.0 | Planned |
| 8 | Gemma 4 26B-A4B | 25.8B | Apache 2.0 | Planned |
| 9 | Muse Glimmer 1.5 | 29.8B | Apache 2.0 | Planned |

Sizes come from the weights each developer published on Hugging Face.

## Why this order

I group models by what their attention code shares, because one kernel can then serve several of them.

- **Qwen3.8-27B and Qwen3.6-27B** have the same text config, setting for setting. A kernel written
  for one has the right shapes for the other, so I test both.
- **Qwen3.6-35B-A3B and Ornith 1.5 35B-A3B** use the same attention design as the two above, with
  fewer heads. Their attention settings match each other.
- **Qwen4-35B-A3B** prepares its queries and keys the same way, with the same head layout as those
  two. After that it's different: it picks up to 2,048 earlier tokens and attends only to those. That
  needs a sparse attention kernel of its own, so it comes after the other Qwen models.
- **Gemma 4 31B and 26B-A4B** share one attention design. The head counts differ.
- **Muse Glimmer 1.5** has its own mix: a 2K window in three layers out of four, and full attention
  without rotary positions in the fourth. It's last because no other model here shares that mix, not
  because it matters least.
- **Inkling 2 Mini** uses learned relative positions instead of rotary ones, so the shared kernel
  below doesn't fit it. I'll profile it first, and only write a kernel if the profile shows a use for one.

## The shared step

Eight of the nine models, all except Inkling 2 Mini, do the same two things before attention: they
normalize the queries and keys, then apply rotary positions. (Muse Glimmer 1.5 skips the rotary part
in its full-attention layers.) The details differ, such as the head size and how much of each head is
rotated. So I plan one Triton kernel that joins both steps, with settings per model, starting with
Gemma 4 31B.

Seven of those eight, all except Qwen4-35B-A3B, also have layers that attend to the whole prompt for
every new token. That's where split-KV decoding is meant to help with long prompts. I'll start it on
Qwen3.8-27B.

## What "supported" means

A model counts as supported when its kernels pass the tests on a real GPU, and the raw logs and a
comparison with the best stock option are in this repo. If a kernel loses to stock, it ships switched
off, with its numbers.

## Want another model?

Open an issue. A new model fits best if it's under 50B parameters in total, has an open license, and
people already use it.
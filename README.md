# Corgi Astronaut Slurping Ramen in Zero Gravity

[![Corgi Astronaut Slurping Ramen in Zero Gravity](https://make.fun/badge/u-anhtan7d123-corgi-astronaut-slurping-ramen-in-zero-f73bc4e8.svg)](https://make.fun/bounty/u-anhtan7d123-corgi-astronaut-slurping-ramen-in-zero-f73bc4e8)
[![Rank](https://make.fun/badge/u-anhtan7d123-corgi-astronaut-slurping-ramen-in-zero-f73bc4e8/kontentok413-pixel/corgi-ramen/rank.svg)](https://make.fun/bounty/u-anhtan7d123-corgi-astronaut-slurping-ramen-in-zero-f73bc4e8/leaderboard)
[![Reward](https://make.fun/badge/u-anhtan7d123-corgi-astronaut-slurping-ramen-in-zero-f73bc4e8/kontentok413-pixel/corgi-ramen/reward.svg)](https://make.fun/bounty/u-anhtan7d123-corgi-astronaut-slurping-ramen-in-zero-f73bc4e8/leaderboard)

Submission for the [Corgi Astronaut Slurping Ramen in Zero Gravity](https://make.fun/bounty/u-anhtan7d123-corgi-astronaut-slurping-ramen-in-zero-f73bc4e8) bounty on make.fun.

`entry.png` is an original `1024×1024` procedural illustration rendered deterministically with Pillow (`generate.py`, 2× supersampled and downscaled with Lanczos) featuring a cheerful corgi astronaut floating beside a round spacecraft window overlooking Earth, visor flipped open while slurping wavy instant ramen with chopsticks as broth droplets, scallions, a soft-boiled egg half, a narutomaki fishcake, and rogue noodles drift through zero gravity.

## Run

```bash
python3 -P -s main.py
```

By default, `main.py` (stdlib only, no network access) validates `entry.png` beside it (PNG signature, `1024×1024` `IHDR`, complete chunk walk ending in `IEND`, size ≤ 1 MiB) and copies it to `/output/entry.png`. Set `MAKEFUN_OUTPUT_DIR` to write to a different directory:

```bash
MAKEFUN_OUTPUT_DIR=/tmp/out python3 -P -s main.py
```

To regenerate `entry.png` from source (requires Pillow 10+):

```bash
python3 generate.py
```

## License

MIT — see [LICENSE](LICENSE).

Referral: `x941ctam` — https://make.fun/r/x941ctam

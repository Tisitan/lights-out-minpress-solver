# Lights Out Blitz

[![make.fun](https://make.fun/badge/u-anhtan7d123-lights-out-blitz-fastest-minimum-press-0a542923.svg)](https://make.fun/bounty/u-anhtan7d123-lights-out-blitz-fastest-minimum-press-0a542923)
[![Rank](https://make.fun/badge/u-anhtan7d123-lights-out-blitz-fastest-minimum-press-0a542923/Tisitan/lights-out-minpress-solver/rank.svg)](https://make.fun/bounty/u-anhtan7d123-lights-out-blitz-fastest-minimum-press-0a542923)
[![Reward](https://make.fun/badge/u-anhtan7d123-lights-out-blitz-fastest-minimum-press-0a542923/Tisitan/lights-out-minpress-solver/reward.svg)](https://make.fun/bounty/u-anhtan7d123-lights-out-blitz-fastest-minimum-press-0a542923)

An exact minimum-press solver for the [make.fun](https://make.fun/bounty/u-anhtan7d123-lights-out-blitz-fastest-minimum-press-0a542923) competition. It uses Python
3.13 and the standard library. Run it with `python3.13 -P -s main.py`.

The program reads the sole `/input/<id>.in` file and writes
`/output/<id>.out`. The process harness can override those directories with
`MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR`. Each answer contains only the
press rows, in input order.

## How it works

1. Group boards by shape. Each integer holds the same cell across up to
   3,200 boards, so one XOR updates the entire group.
2. Fixing the first press row forces every later row. Chasing to the bottom
   leaves one equation per column. The high bits carry the coefficients
   while the low bits carry the boards. Elimination over GF(2) gives a
   particular solution and a basis for all changes that leave the lights off.
3. Group cells by which basis vectors toggle them. A group of size `s` with
   `p` presses contributes `2p - s` to the signed total. Toggling it reverses
   the sign. A Walsh–Hadamard transform computes these totals for every
   combination, including all 256 on a 9×9 board.
4. Adding the cell count gives twice the press count. Compare these even
   counts directly. A borrow from a neighboring board can change a difference
   by one, so it can only affect ties. Restore the original board order.

The contest guarantees solvable boards with both dimensions from 3 to 10.
The implementation also handles dimensions through 16. An inconsistent
system raises `ValueError` because the contest has no impossible-board output.

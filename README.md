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

1. Split the input at spaces. Each resulting record starts with the width
   and ends with the next height. Its first byte and length identify the
   shape and whether the next height has two digits. Group matching records
   and pack the same cell across up to 4,608 boards into one integer,
   one byte per board.
2. Fixing the first press row forces every later row. Chasing to the bottom
   leaves one equation per column. The high bits carry the coefficients
   while the low bits carry the boards. Elimination over GF(2) gives a
   particular solution and a basis for all changes that leave the lights off.
3. Group cells by which basis vectors toggle them. A group of size `s` with
   `p` presses contributes `2p - s` to the signed total. Toggling it reverses
   the sign. Adding the board area to the total gives twice the press count.
   A sparse Walsh–Hadamard transform evaluates combinations of the free
   variables, leaving the last variable for a direct comparison.
4. For each pair of solutions that differ in the last variable, the two
   doubled counts are `A+B` and `A-B`. Packing `B+128` makes its high bit
   the comparison flag. Adding that byte or its complement to `A-127`
   gives the smaller doubled count plus a bit identifying the winner.
   This leaves 128 scores to scan for a 9×9 board, covering all 256 solutions.
5. The largest change between two solutions on any contest shape is 48
   cells. Score differences thus lie between −97 and 97. A borrow from
   the preceding byte can subtract one, which preserves the sign test for
   every unequal pair. Scan backwards, keeping the winning index relative
   to the current index using XOR. Restore input order by popping each
   answer from its group's stack.

The contest guarantees solvable boards with both dimensions from 3 to 10.
The record parser and byte arithmetic rely on these bounds. An inconsistent
system raises `ValueError` because the contest has no impossible-board output.

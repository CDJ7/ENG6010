# Runs invalidated by the actor-clipping bug (5 Dec 2026)

These runs were trained with a bug in `dreamer/agent.py: Agent.imagine` (fixed in the commit that adds this note):
imagined actions were clipped to [-1, 1] **before** the REINFORCE log-probability was taken. With the actor's
standard deviation near 1, a large share of samples sits exactly on the bounds, and the score of a clipped sample
pushes the mean toward that bound whatever the advantage. Within ~2,500 env steps the actor's mean saturated at
the corners (tanh-mean = (-1, -1, +1) for every state: vx 0, vy -0.15 m/s, wz +0.5 rad/s, i.e. strafing while
spinning), its gradient vanished (grad/actor 0.035 -> 0.0006, `main_s0/train.csv`) and the std went to its maximum.
The 2-D evaluation stopped changing (identical eval rows at 5k and 10k steps in `main_s*/eval.csv`).

* `main_s0..2`: stopped at ~10k of 60k steps. Not used for any result.
* `pilot_reinforce_s0` (buggy REINFORCE) vs `pilot_backprop_s0` (back-propagation through the dynamics, which never
  clipped and so was not affected): the comparison is invalid because the REINFORCE side was broken.

Kept only as a record of the failure (the files are not quoted anywhere as results).

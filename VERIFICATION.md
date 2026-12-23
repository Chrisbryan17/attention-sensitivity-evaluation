# Verification
On 2026-12-23, all 7 unittest methods passed on Python 3.12.16 / PyTorch
2.16.0+cpu with one thread. The projected salience at three channel coordinates
was compared to automatic-differentiation Jacobian-vector products, summing every
key token and KV head on a seeded two-token fixture. Other checks cover identity
projection, zero/single-token cases, causality, shape, and invalid projection.
This is bounded local derivative verification, not end-to-end compression
certification or a reproduction of the historical full-model experiment.

#!/bin/bash
# Reproduces every number, table and figure (about 6 h on two CPU cores).
set -e
export OMP_NUM_THREADS=1
mkdir -p logs results cache figs paper
python3 data.py                                   # frames from the exact OTFS chain (~2 min)
train(){ for v in "$@"; do python3 train.py $v 2000 > logs/$v.log; done; }
train full lista nocorr gmap noaware & train nods narrow nodk rank3 plain rank9 & wait
python3 train.py cnn 8000 > logs/cnn.log
python3 train.py full 2000 43 > logs/full_s43.log
python3 train.py full 2000 44 > logs/full_s44.log
python3 tune.py                                   # FISTA weight on the validation set
python3 theory.py                                 # checks of Propositions 1 and 4
python3 eval.py                                   # estimation experiments
python3 extra.py                                  # PAPR, in-window residual
python3 ber.py                                    # link-level BER
python3 tables.py paper && python3 figures.py figs

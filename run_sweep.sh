#!/bin/bash
source ~/.bashrc
job_slot_to_gpu=(-1 2 3 4 5 6 7)

env_parallel --eta --header : -j $((${#job_slot_to_gpu[@]} - 1)) CUDA_VISIBLE_DEVICES='${job_slot_to_gpu[{%}]}' 'python distances_to_structure.py rng_seed={rng_seed} cif={cif}' ::: cif 7pzt 7r5b 8ok3 ::: rng_seed 35 163 644 752 829 457 624 936 493 230

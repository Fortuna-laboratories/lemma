#!/bin/sh
# The two wrong tiled products: one barrier per tile (a race), and a tile of A read transposed.
PTX=wrong/mm_one_barrier.ptx python run_mm.py
PTX=wrong/mm_transposed_tile.ptx TRANSPOSED=1 python run_mm.py

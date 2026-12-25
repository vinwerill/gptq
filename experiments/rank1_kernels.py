"""Experimental FP32 rank-1 update kernels; no changes to production GPTQ."""
import torch
import triton
import triton.language as tl

@triton.jit
def update_kernel(W, E, H, ROWS:tl.constexpr, COLS:tl.constexpr, START:tl.constexpr,
                  WS:tl.constexpr, ES:tl.constexpr, HS:tl.constexpr,
                  TILE:tl.constexpr, COALESCED:tl.constexpr):
    idx=tl.program_id(0)*TILE+tl.arange(0,TILE)
    remaining=COLS-START
    if COALESCED:
        row=idx//remaining
        col=idx%remaining+START
    else:
        row=idx%ROWS
        col=idx//ROWS+START
    mask=idx<ROWS*remaining
    w=tl.load(W+row*WS+col,mask,other=0)
    e=tl.load(E+row*ES,mask,other=0)
    h=tl.load(H+(col-START)*HS,mask,other=0)
    # Disable contraction to match separate multiply/subtract rounding.
    result=w-e*h
    tl.store(W+row*WS+col,result,mask)

def update(w,e,h,start,tile=256,coalesced=True,num_warps=4):
    rows,cols=w.shape
    update_kernel[(triton.cdiv(rows*(cols-start),tile),)](
        w,e,h,rows,cols,start,w.stride(0),e.stride(0),h.stride(0),
        tile,coalesced,enable_fp_fusion=False,num_warps=num_warps)


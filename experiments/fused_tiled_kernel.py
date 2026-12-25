"""Experimental per-column GPTQ fusion, FP32, 4-bit asymmetric per-channel."""
import torch,triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def column_kernel(W,Q,E,L,H,S,Z,ROWS:tl.constexpr,COLS:tl.constexpr,STRIDE:tl.constexpr,WCOL:tl.constexpr,
                  HSTRIDE:tl.constexpr,HSTRIDE1:tl.constexpr,start,R:tl.constexpr,C:tl.constexpr):
    rows=tl.program_id(0)*R+tl.arange(0,R)
    cols=tl.arange(0,C)
    valid=rows<ROWS
    w=tl.load(W+rows*STRIDE+start*WCOL,valid,other=0)
    scale=tl.load(S+rows,valid,other=1)
    zero=tl.load(Z+rows,valid,other=0)
    d=tl.load(H+start*HSTRIDE+start*HSTRIDE1)
    code=libdevice.nearbyint(tl.div_rn(w,scale))+zero
    code=tl.minimum(tl.maximum(code,0.),15.)
    q=scale*(code-zero)
    diff=w-q
    err=tl.div_rn(diff,d)
    loss=tl.div_rn(diff*diff,d*d)
    tl.store(Q+rows*COLS+start,q,valid)
    tl.store(E+rows*COLS+start,err,valid)
    tl.store(L+rows*COLS+start,loss,valid)
    tl.debug_barrier()
    mask=valid[:,None] & (cols[None,:]>=start) & (cols[None,:]<COLS)
    old=tl.load(W+rows[:,None]*STRIDE+cols[None,:]*WCOL,mask,other=0)
    h=tl.load(H+start*HSTRIDE+cols*HSTRIDE1,cols<COLS,other=0)
    tl.store(W+rows[:,None]*STRIDE+cols[None,:]*WCOL,old-err[:,None]*h[None,:],mask)

def fused_column(w,q,e,loss,h,scale,zero,start,row_tile=8,warps=4):
    rows,cols=w.shape
    column_kernel[(triton.cdiv(rows,row_tile),)](w,q,e,loss,h,scale,zero,rows,cols,w.stride(0),w.stride(1),h.stride(0),h.stride(1),start,row_tile,triton.next_power_of_2(cols),enable_fp_fusion=False,num_warps=warps)



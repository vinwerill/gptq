from pathlib import Path
src=Path('experiments/column_fusion.py').read_text(encoding='utf-8-sig')
src=src.replace('COLS:tl.constexpr,STRIDE:tl.constexpr,','COLS:tl.constexpr,STRIDE:tl.constexpr,WCOL:tl.constexpr,')
src=src.replace('rows*STRIDE+start,','rows*STRIDE+start*WCOL,').replace('rows[:,None]*STRIDE+cols[None,:]','rows[:,None]*STRIDE+cols[None,:]*WCOL')
src=src[:src.index('def fused_column(')]+'''def fused_column(w,q,e,loss,h,scale,zero,start,row_tile=8,warps=4):
    rows,cols=w.shape
    column_kernel[(triton.cdiv(rows,row_tile),)](w,q,e,loss,h,scale,zero,rows,cols,w.stride(0),w.stride(1),h.stride(0),h.stride(1),start,row_tile,triton.next_power_of_2(cols),enable_fp_fusion=False,num_warps=warps)
'''
src=src.replace('    mask=valid[:,None]', '    tl.debug_barrier()\n    mask=valid[:,None]')
Path('experiments/fused_tiled_kernel.py').write_text(src)



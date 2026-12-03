"""Synthetic-field decoder. Fit the original sites; verify all sites on CUDA."""

import cupy as cp
import numpy as np
import torch

from gyrorestore.field import decode

_CHECK = cp.RawKernel(
    r"""
extern "C" __global__ void check(const float* f,const double* m,int h,int w,
                                 double limit2,int* failed) {
    int n=h*w, i=threadIdx.x+blockDim.x*blockIdx.x;
    if(i>=n) return;
    double x=2*(i%w),y=2*(i/w),mx=0,my=0,dx=0,dy=0;
    for(int k=0;k<4;k++){mx+=f[2*k*n+i];my+=f[(2*k+1)*n+i];}
    for(int k=0;k<9;k++){
        const double* p=m+9*k;
        double z=p[6]*x+p[7]*y+p[8];
        double ex=(p[0]*x+p[1]*y+p[2])/z-(x+(dx-mx));
        double ey=(p[3]*x+p[4]*y+p[5])/z-(y+(dy-my));
        if(!(ex*ex+ey*ey < limit2)){atomicExch(failed,1);return;}
        if(k<8){dx+=f[2*k*n+i];dy+=f[(2*k+1)*n+i];}
    }
}
""",
    "check",
    options=("--fmad=false",),
)


def fast_decode(field, device_field):
    channels, h, w = field.shape
    if (
        channels != 16
        or min(h, w) < 4
        or field.dtype != np.float32
        or device_field.shape != field.shape
        or device_field.dtype != torch.float32
        or device_field.device != torch.device("cuda", torch.cuda.current_device())
        or not device_field.is_contiguous()
    ):
        raise ValueError("Expected matching float32 CHW fields and a contiguous CUDA copy.")
    iy = np.unique(np.linspace(0, h - 1, min(h, 12)).astype(int))
    ix = np.unique(np.linspace(0, w - 1, min(w, 20)).astype(int))
    y, x = np.meshgrid(2 * iy, 2 * ix, indexing="ij")
    src = np.stack((x.ravel(), y.ravel(), np.ones(x.size)), -1)
    vectors = field[:, iy[:, None], ix].transpose(1, 2, 0)
    delta = vectors.astype("d").reshape(-1, 8, 2).cumsum(1)
    offset = np.concatenate((np.zeros((len(src), 1, 2)), delta), 1)
    offset -= offset[:, 4:5].copy()
    scale = np.array([[1 / w, 0, -1], [0, 1 / h, -1], [0, 0, 1]])
    a, b = (src @ scale.T)[:, :2].T
    zero, one = np.zeros_like(a), np.ones_like(a)
    poses = []
    for k in range(9):
        tgt = src.copy()
        tgt[:, :2] += offset[:, k]
        u, v = (tgt @ scale.T)[:, :2].T
        design = np.concatenate(
            (
                np.stack((a, b, one, zero, zero, zero, -u * a, -u * b), 1),
                np.stack((zero, zero, zero, a, b, one, -v * a, -v * b), 1),
            )
        )
        sol = np.linalg.lstsq(design, np.concatenate((u, v)), rcond=None)[0]
        pose = np.linalg.inv(scale) @ np.append(sol, 1).reshape(3, 3) @ scale
        poses.append(pose / pose[2, 2])
    poses = np.stack(poses)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        flag = cp.zeros(1, dtype=cp.int32)
        _CHECK(
            ((h * w + 255) // 256,),
            (256,),
            (
                cp.from_dlpack(device_field),
                cp.asarray(poses),
                np.int32(h),
                np.int32(w),
                np.float64((0.001 - 1e-10) ** 2),
                flag,
            ),
        )
        if int(flag.get()[0]):
            return decode(field.transpose(1, 2, 0))
    return poses

"""CUDA kernels for the frozen full-frame GyroVD benchmark (CuPy + PyTorch).

All arrays are owned by PyTorch; CuPy enqueues NVRTC-compiled launches on the
active PyTorch stream. Forward and transpose use the bilinear coefficients,
trapezoidal exposure weights and all-poses support convention of exposure.metal.
"""

from functools import partial

import numpy as np
import torch

from gyrorestore.exposure import update
from gyrorestore.initializer import predict
from gyrorestore.pipeline import Restorer
from gyrorestore.readout import features

SOURCE = r"""
__device__ inline void footprint(float u, float v, int h, int w,
                                 float exposure, int *ids, float *a) {
    int l = min(w-1,max(0,(int)floorf(u))), t = min(h-1,max(0,(int)floorf(v)));
    int r = min(w-1,l+1), b = min(h-1,t+1);
    float dx = u-l, dy = v-t;
    ids[0]=t*w+l; ids[1]=t*w+r; ids[2]=b*w+l; ids[3]=b*w+r;
    a[0]=(1-dx)*(1-dy)*exposure; a[1]=dx*(1-dy)*exposure;
    a[2]=(1-dx)*dy*exposure; a[3]=dx*dy*exposure;
}
__device__ inline void project(const float *m, float x, float y,
                               float &u, float &v, float &z) {
    z=m[6]*x+m[7]*y+m[8];
    u=(m[0]*x+m[1]*y+m[2])/z;
    v=(m[3]*x+m[4]*y+m[5])/z;
}
extern "C" __global__ void expose(const float *rgb, const float *poses,
                                  const float *weights, int h, int w, int q,
                                  float *out, unsigned char *valid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, n=h*w;
    if(i>=n) return;
    float x=i%w, y=i/w, sum[3]={0,0,0};
    bool ok=true;
    for(int k=0;k<q;++k) {
        float u,v,z; project(poses+9*k,x,y,u,v,z);
        if(z<=1e-8f || u<0 || v<0 || u>w-1 || v>h-1) {ok=false; break;}
        int ids[4]; float a[4];
        footprint(u,v,h,w,weights[k],ids,a);
        #pragma unroll
        for(int c=0;c<3;c++) {
            const float *ch=rgb+c*n;
            sum[c]+=a[0]*ch[ids[0]]+a[1]*ch[ids[1]]+a[2]*ch[ids[2]]+a[3]*ch[ids[3]];
        }
    }
    valid[i]=ok;
    for(int c=0;c<3;c++) out[c*n+i]=ok?sum[c]:0;
}
extern "C" __global__ void transpose_score(const float *resid, const unsigned char *mask,
                                           const float *poses, const float *weights,
                                           int h, int w, int q, float *sum) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, n=h*w;
    if(i>=n || !mask[i]) return;
    float x=i%w, y=i/w, value[4]={resid[i],resid[n+i],resid[2*n+i],1.f};
    for(int k=0;k<q;++k) {
        float u,v,z; project(poses+9*k,x,y,u,v,z);
        int ids[4]; float a[4]; footprint(u,v,h,w,weights[k],ids,a);
        #pragma unroll
        for(int j=0;j<4;j++) if(a[j]!=0) {
            #pragma unroll
            for(int c=0;c<4;c++) atomicAdd(sum+c*n+ids[j],a[j]*value[c]);
        }
    }
}
extern "C" __global__ void forest(const float *x, const int4 *nodes,
                                  const float *values, const int *roots, int n, float *y) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=3*n) return;
    int channel=i/n, p=i%n;
    float total=0;
    for(int j=0;j<96;j++) {
        int k=roots[channel*96+j]; int4 a=nodes[k];
        while(a.x>=0) {k=(x[a.x*n+p]<=values[k])?a.y:a.z; a=nodes[k];}
        total+=values[k];
    }
    y[i]=total;
}
"""


class CudaKernels:
    def __init__(self):
        import cupy as cp

        self.cp = cp
        module = cp.RawModule(code=SOURCE, options=("--std=c++11",))
        self.kernels = {k: module.get_function(k) for k in ("expose", "transpose_score", "forest")}
        self.last_input = self.last_geometry = self.last_render = None

    def launch(self, name, n, *args):
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            arrays = tuple(
                cp.from_dlpack(a.detach()) if isinstance(a, torch.Tensor) else np.int32(a)
                for a in args
            )
            self.kernels[name](((n + 255) // 256,), (256,), arrays)

    def render(self, x, geometry):
        # The two frozen readouts request the identical initial prediction and poses.
        if x is self.last_input and geometry is self.last_geometry:
            return self.last_render
        h, w = x.shape[-2:]
        poses = torch.as_tensor(geometry, device=x.device, dtype=x.dtype).contiguous()
        q = len(poses)
        weights = x.new_full((q,), 1 / (q - 1))
        weights[[0, -1]] *= 0.5
        blurred = x.new_empty((3, h, w))
        valid = torch.empty((h, w), device=x.device, dtype=torch.uint8)
        self.launch("expose", h * w, x.contiguous(), poses, weights, h, w, q, blurred, valid)
        self.last_input, self.last_geometry = x, geometry
        self.last_render = (blurred, valid, (poses, weights))
        return self.last_render

    def transpose(self, residual, mask, ctx):
        poses, weights = ctx
        h, w = mask.shape
        out = residual.new_zeros((4, h, w))
        self.launch(
            "transpose_score",
            h * w,
            residual.contiguous(),
            mask.to(torch.uint8).contiguous(),
            poses,
            weights,
            h,
            w,
            len(poses),
            out,
        )
        return out


class CudaRestorer(Restorer):
    """Frozen CUDA restorer for synthetic stills and the video benchmark."""

    def __init__(self, checkpoint):
        if not torch.cuda.is_available():
            raise RuntimeError("The CUDA backend requires an NVIDIA GPU and CUDA-enabled PyTorch.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self._load_parameters(checkpoint, "cuda")
        self.cuda_ops = CudaKernels()
        operators = dict(render_fn=self.cuda_ops.render, transpose_fn=self.cuda_ops.transpose)
        self.update = partial(update, **operators)
        self.features = partial(features, **operators)
        self.arrays = self._forest_arrays("cuda")

    @torch.inference_mode()
    def synthetic(self, image, field, *, before_trees=False):
        from . import poses
        from .cuda_field import fast_decode

        if (
            image.shape != (720, 1280, 3)
            or image.dtype != np.uint8
            or field.shape != (360, 640, 16)
            or field.dtype != np.float32
        ):
            raise ValueError("Expected uint8 RGB 720x1280 and float32 field 360x640x16.")
        host_field = np.ascontiguousarray(field.transpose(2, 0, 1))
        device_field = torch.from_numpy(host_field).cuda()
        y = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).cuda().float() / 255
        initial = predict(self.net, y, device_field).clamp(0, 1)
        knots = np.linalg.inv(fast_decode(host_field, device_field))
        geometry = poses.retime(poses.corrected(np.repeat(knots, 10, axis=0)[:81])[0]).astype("f")
        out = self._correct_initial(y, initial, image, geometry)
        if not before_trees:
            out = self._tree_finish(y, initial, out, geometry)
        return (out * 255).byte().permute(1, 2, 0).cpu().numpy()

    def _correct_initial(self, y, initial, image, geometry):
        return super()._correct_initial(y, initial, image, geometry, self.update)

    def _tree_finish(self, y, initial, base, geometry):
        a = self.features(y, initial, geometry).contiguous()
        delta = torch.empty_like(base, memory_format=torch.contiguous_format)
        n = base.shape[-1] * base.shape[-2]
        self.cuda_ops.launch("forest", 3 * n, a, *self.arrays, n, delta)
        return (base + delta.clamp(-0.05, 0.05)).clamp(0, 1)

#include <metal_stdlib>
using namespace metal;
inline float3 project_point(constant float* h, float x, float y) {
    return float3(h[0]*x+h[1]*y+h[2], h[3]*x+h[4]*y+h[5], h[6]*x+h[7]*y+h[8]);
}
kernel void expose(device const float* rgb, constant float* poses, constant float* weights, constant int* dims,
                   device float* blurred, device uchar* valid, uint i [[thread_position_in_grid]]) {
    int h=dims[0],w=dims[1],q=dims[2],n=h*w;
    if(i>=uint(n))return;
    float x=float(i%w),y=float(i/w);float3 sum=0;bool ok=true;
    for(int k=0;k<q;k++) {
        float3 p=project_point(poses+9*k,x,y);float u=p.x/p.z,v=p.y/p.z;
        if(p.z<=1e-8f||u<0||v<0||u>w-1||v>h-1){ok=false;break;}
        int l=int(u),t=int(v),r=min(w-1,l+1),b=min(h-1,t+1);
        float dx=u-l,dy=v-t;
        int4 ids=int4(t*w+l,t*w+r,b*w+l,b*w+r);
        float4 a=float4((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy)*weights[k];
        for(int c=0;c<3;c++) {
            int4 j=ids+c*n;
            sum[c]+=dot(a,float4(rgb[j.x],rgb[j.y],rgb[j.z],rgb[j.w]));
        }
    }
    valid[i]=uchar(ok);
    for(int c=0;c<3;c++)blurred[c*n+i]=ok?sum[c]:0;
}
kernel void transpose_score(device const float* residual, device const uchar* mask, constant float* poses,
                            constant float* weights, constant int* dims, device atomic_float* total, uint i [[thread_position_in_grid]]) {
    int h=dims[0],w=dims[1],q=dims[2],n=h*w;
    if(i>=uint(n)||!mask[i])return;
    float4 value=float4(residual[i],residual[n+i],residual[2*n+i],1);
    float x=float(i%w),y=float(i/w);
    for(int k=0;k<q;k++) {
        float3 p=project_point(poses+9*k,x,y);float u=p.x/p.z,v=p.y/p.z;
        int l=clamp(int(floor(u)),0,w-1),t=clamp(int(floor(v)),0,h-1),r=min(w-1,l+1),b=min(h-1,t+1);
        float dx=u-l,dy=v-t;
        int4 ids=int4(t*w+l,t*w+r,b*w+l,b*w+r);
        float4 a=float4((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy)*weights[k];
        for(int j=0;j<4;j++) {
            if(a[j]==0)continue;
            for(int c=0;c<4;c++)atomic_fetch_add_explicit(total+c*n+ids[j],a[j]*value[c],memory_order_relaxed);
        }
    }
}
kernel void field_error(device const float* field, constant float* poses, constant int* dims,
                        device float* errors, uint i [[thread_position_in_grid]]) {
    int h=dims[0],w=dims[1];if(i>=uint(h*w))return;
    float x=2.f*(i%w),y=2.f*(i/w);float2 observed=float2(0);
    for(int k=0;k<4;k++)observed-=float2(field[16*i+2*k],field[16*i+2*k+1]);
    float worst=0;
    for(int k=0;k<9;k++) {
        float3 p=project_point(poses+9*k,x,y);
        float2 delta=p.xy/p.z-float2(x,y)-observed;
        worst=max(worst,dot(delta,delta));
        if(k<8)observed+=float2(field[16*i+2*k],field[16*i+2*k+1]);
    }
    errors[i]=worst;
}

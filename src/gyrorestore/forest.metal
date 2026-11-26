
#include <metal_stdlib>
using namespace metal;
kernel void forest(device const float* x,device const int4* node,device const float* val,device const int* roots,device float* y,constant uint& n,uint i [[thread_position_in_grid]]){
    uint channel=i/n,p=i%n;float sum=0;
    for(uint j=0;j<96;j++){
        int k=roots[channel*96+j];int4 a=node[k];
        while(a.x>=0){k=x[a.x*n+p]<=val[k]?a.y:a.z;a=node[k];}
        sum+=val[k];
    }
    y[i]=sum;
}

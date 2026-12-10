// SPDX-License-Identifier: MIT
// One block per logical row. Gather geometry logits without arithmetic, while
// retaining the full8100 nonfinite guard (including discarded illegal logits).
extern "C" __global__ void jieqi_policy_gather(
    const float* source, const unsigned short* actions, float* compact,
    unsigned* invalid) {
  const unsigned row=blockIdx.x, lane=threadIdx.x;
  unsigned bad=0;
  for (unsigned i=lane;i<8100;i+=256) {
    const unsigned bits=__float_as_uint(source[row*8100+i]);
    bad|=(bits&0x7f800000u)==0x7f800000u;
  }
  for (unsigned i=lane;i<2550;i+=256) compact[row*2550+i]=source[row*8100+actions[i]];
  for (int offset=16;offset;offset>>=1) bad|=__shfl_down_sync(0xffffffffu,bad,offset);
  __shared__ unsigned warp_bad[8];
  if ((lane&31)==0) warp_bad[lane>>5]=bad;
  __syncthreads();
  if (lane==0) {
    unsigned result=0;
    for (int i=0;i<8;++i) result|=warp_bad[i];
    invalid[row]=result;
  }
}
